
import os
import json
import psycopg


MINIMUM_RECORDS = 50


def main():
    database_url = os.environ.get("DATABASE_URL")

    if not database_url:
        raise EnvironmentError("DATABASE_URL is missing")

    query = """
        SELECT COUNT(*)
        FROM public.prediction_logs p
        CROSS JOIN public.monitoring_state m
        WHERE m.id = 1
          AND (p.created_at, p.id) >
              (
                  m.last_successful_monitoring_at,
                  m.last_successful_prediction_id
              )
    """

    with psycopg.connect(
        database_url,
        connect_timeout=10,
        sslmode="require"
    ) as conn:

        record_count = conn.execute(query).fetchone()[0]

    result = {
        "record_count": record_count,
        "minimum_records": MINIMUM_RECORDS,
        "ready": record_count >= MINIMUM_RECORDS
    }

    print(json.dumps(result))

    if result["ready"]:
        print("Batch threshold reached. Monitoring can proceed.")
    else:
        print("Insufficient data. Waiting for more records.")


if __name__ == "__main__":
    main()
