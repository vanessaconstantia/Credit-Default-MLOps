
import random
import time
import requests

API_URL = "http://127.0.0.1:8000/predict"
TOTAL_RECORDS = 50

random.seed(42)


def generate_application():

    age = random.randint(21, 70)

    limit_bal = random.choice([
        10000, 20000, 50000, 100000,
        150000, 200000, 300000, 500000
    ])

    sex = random.choice([1, 2])
    education = random.choice([1, 2, 3, 4])
    marriage = random.choice([1, 2, 3])

    # Payment status:
    # -2 = No consumption
    # -1 = Paid in full
    #  0 = Revolving credit
    #  1+ = Payment delay
    payment_status = [
        random.choice([-2, -1, 0, 1, 2, 3])
        for _ in range(6)
    ]

    bill_amounts = [
        round(random.uniform(0, limit_bal * 1.5), 2)
        for _ in range(6)
    ]

    payment_amounts = [
        round(random.uniform(0, limit_bal * 0.5), 2)
        for _ in range(6)
    ]

    return {
        "LIMIT_BAL": float(limit_bal),
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,

        "PAY_1": payment_status[0],
        "PAY_2": payment_status[1],
        "PAY_3": payment_status[2],
        "PAY_4": payment_status[3],
        "PAY_5": payment_status[4],
        "PAY_6": payment_status[5],

        "BILL_AMT1": bill_amounts[0],
        "BILL_AMT2": bill_amounts[1],
        "BILL_AMT3": bill_amounts[2],
        "BILL_AMT4": bill_amounts[3],
        "BILL_AMT5": bill_amounts[4],
        "BILL_AMT6": bill_amounts[5],

        "PAY_AMT1": payment_amounts[0],
        "PAY_AMT2": payment_amounts[1],
        "PAY_AMT3": payment_amounts[2],
        "PAY_AMT4": payment_amounts[3],
        "PAY_AMT5": payment_amounts[4],
        "PAY_AMT6": payment_amounts[5],
    }


def main():

    success_count = 0
    failed_count = 0

    print("Generating simulated credit predictions...")
    print(f"Target records: {TOTAL_RECORDS}\n")

    for i in range(TOTAL_RECORDS):

        application = generate_application()

        try:
            response = requests.post(
                API_URL,
                json=application,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            required_fields = [
                "prediction",
                "probability_default",
                "risk",
                "log_saved"
            ]

            if not all(field in result for field in required_fields):
                failed_count += 1
                print(f"[{i + 1}/{TOTAL_RECORDS}] Invalid API response")
                continue

            if result.get("log_saved") is True:
                success_count += 1
            else:
                failed_count += 1

            print(
                f"[{i + 1}/{TOTAL_RECORDS}] "
                f"Prediction={result['prediction']} | "
                f"Probability={result['probability_default']:.4f} | "
                f"Risk={result['risk']} | "
                f"Logged={result['log_saved']}"
            )

        except requests.RequestException as error:
            failed_count += 1
            print(f"[{i + 1}/{TOTAL_RECORDS}] ERROR: {error}")

        time.sleep(0.2)

    print("\n========== SUMMARY ==========")
    print(f"Successfully logged: {success_count}")
    print(f"Failed: {failed_count}")
    print("=============================")


if __name__ == "__main__":
    main()
