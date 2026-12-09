const form = document.getElementById("predictionForm");
const result = document.getElementById("result");
const errorBox = document.getElementById("error");
const riskLabel = document.getElementById("riskLabel");
const riskBadge = document.getElementById("riskBadge");
const probabilityText = document.getElementById("probabilityText");
const probabilityBar = document.getElementById("probabilityBar");
const predictionText = document.getElementById("predictionText");
const resetBtn = document.getElementById("resetBtn");

const numericFields = [
  "LIMIT_BAL", "AGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
  "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
  "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
];

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.classList.add("hidden");
  result.classList.add("hidden");

  const data = Object.fromEntries(new FormData(form).entries());
  numericFields.forEach((key) => data[key] = Number(data[key]));
  data.SEX = Number(data.SEX);
  data.EDUCATION = Number(data.EDUCATION);
  data.MARRIAGE = Number(data.MARRIAGE);

  const button = form.querySelector(".predict-btn");
  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Predicting...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    });

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    const probability = Number(payload.probability_default);
    const percentage = probability * 100;

    riskLabel.textContent = payload.risk;
    riskBadge.textContent = payload.risk;

    // Update risk badge styling
    riskBadge.classList.remove(
      "low-risk",
      "medium-risk",
      "high-risk"
    );

    if (payload.risk === "High Risk") {
      riskBadge.classList.add("high-risk");
    } else if (payload.risk === "Medium Risk") {
      riskBadge.classList.add("medium-risk");
    } else {
      riskBadge.classList.add("low-risk");
    }

    probabilityText.textContent = `${percentage.toFixed(1)}%`;
    probabilityBar.style.width = `${percentage}%`;
    predictionText.textContent = payload.prediction === 1 ? "Default" : "Non-default";

    result.classList.remove("hidden");
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.classList.remove("hidden");
  } finally {
    button.disabled = false;
    button.querySelector("span:first-child").textContent = "Predict Default Risk";
  }
});

resetBtn.addEventListener("click", () => {
  result.classList.add("hidden");
  form.scrollIntoView({ behavior: "smooth", block: "start" });
});
