const translations = {
  en: {
    course: "Production-ready ML",
    apiDocs: "API docs",
    pageOptions: "Page options",
    language: "Language",
    title: "Maternal Health Risk Classification",
    intro: "Enter six measurements or load an example to see how the model classifies the record.",
    measurements: "Measurements",
    examples: "Load sample measurements",
    tryExample: "Load an example",
    exampleA: "Example A",
    exampleB: "Example B",
    age: "Age",
    years: "years",
    heartRate: "Heart rate",
    bpm: "bpm",
    systolic: "Systolic blood pressure",
    diastolic: "Diastolic blood pressure",
    glucose: "Blood glucose",
    glucoseNote: "Use the dataset’s original scale. Its glucose unit is unresolved.",
    temperature: "Body temperature",
    predict: "Predict risk",
    running: "Predicting…",
    clear: "Clear",
    prediction: "Prediction",
    idle: "Awaiting measurements",
    idleDetail: "The predicted risk category will appear here.",
    resultDetail: "Predicted category for the measurements above.",
    categories: "Risk categories",
    low: "Low risk",
    mid: "Medium risk",
    high: "High risk",
    missing: "Enter a value.",
    invalid: "Enter a finite number.",
    error: "Prediction unavailable",
    errorDetail: "The service could not complete the prediction. Try again.",
    researchNote: "Course research demonstration. Clinical use requires independent validation.",
  },
  "zh-CN": {
    course: "生产级机器学习",
    apiDocs: "API 文档",
    pageOptions: "页面选项",
    language: "语言",
    title: "孕产妇健康风险分类",
    intro: "填写六项测量数据或载入示例，查看模型对该记录的风险分类。",
    measurements: "测量数据",
    examples: "载入测量数据示例",
    tryExample: "载入示例",
    exampleA: "示例 A",
    exampleB: "示例 B",
    age: "年龄",
    years: "岁",
    heartRate: "心率",
    bpm: "次/分钟",
    systolic: "收缩压",
    diastolic: "舒张压",
    glucose: "血糖",
    glucoseNote: "请沿用数据集的原始数值尺度。血糖单位尚未确认。",
    temperature: "体温",
    predict: "预测风险",
    running: "正在预测…",
    clear: "清空",
    prediction: "预测结果",
    idle: "等待输入",
    idleDetail: "预测出的风险等级会显示在这里。",
    resultDetail: "根据上方测量数据得出的预测等级。",
    categories: "风险等级",
    low: "低风险",
    mid: "中风险",
    high: "高风险",
    missing: "请输入数值。",
    invalid: "请输入有限数值。",
    error: "预测未完成",
    errorDetail: "服务未能完成预测，请重试。",
    researchNote: "本页面用于课程研究展示。临床使用需要独立验证。",
  },
};

// The first two rows in demo/batch_input.csv.
const samples = [
  { Age: 25, SystolicBP: 120, DiastolicBP: 80, BS: 6.5, BodyTemp: 98.6, HeartRate: 80 },
  { Age: 40, SystolicBP: 150, DiastolicBP: 100, BS: 8.0, BodyTemp: 99.0, HeartRate: 95 },
];
const riskLabels = { "low risk": "low", "mid risk": "mid", "high risk": "high" };
const languageKey = "maternal-risk-language";
const form = document.querySelector("#prediction-form");
const controls = form.querySelector("fieldset");
const fields = [...form.querySelectorAll("input")];
const submit = document.querySelector("#predict");
const result = document.querySelector("#result");
const resultValue = document.querySelector("#result-value");
const resultDetail = document.querySelector("#result-detail");
const categories = [...document.querySelectorAll("[data-risk]")];
const languageButtons = [...document.querySelectorAll("[data-language]")];
let language = "en";

function fieldError(field) {
  if (field.validity.badInput) return "invalid";
  if (field.validity.valueMissing) return "missing";
  return Number.isFinite(field.valueAsNumber) ? "" : "invalid";
}

function renderFieldError(field, error = "") {
  const message = document.getElementById(`${field.id}-error`);
  field.setAttribute("aria-invalid", String(Boolean(error)));
  message.textContent = error ? translations[language][error] : "";
  message.hidden = !error;
}

function showResult(state) {
  const copy = translations[language];
  result.dataset.state = state;
  submit.textContent = controls.disabled ? copy.running : copy.predict;
  switch (state) {
    case "idle":
      resultValue.textContent = copy.idle;
      resultDetail.textContent = copy.idleDetail;
      break;
    case "pending":
      resultValue.textContent = copy.running;
      resultDetail.textContent = "";
      break;
    case "error":
      resultValue.textContent = copy.error;
      resultDetail.textContent = copy.errorDetail;
      break;
    default:
      resultValue.textContent = copy[state];
      resultDetail.textContent = copy.resultDetail;
  }
  for (const category of categories) {
    if (category.dataset.risk === state) category.setAttribute("aria-current", "true");
    else category.removeAttribute("aria-current");
  }
}

function setLanguage(nextLanguage) {
  language = nextLanguage;
  const copy = translations[language];
  document.documentElement.lang = language;
  document.title = copy.title;
  for (const element of document.querySelectorAll("[data-i18n]")) {
    element.textContent = copy[element.dataset.i18n];
  }
  for (const element of document.querySelectorAll("[data-i18n-aria]")) {
    element.setAttribute("aria-label", copy[element.dataset.i18nAria]);
  }
  for (const button of languageButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.language === language));
  }
  for (const field of fields) {
    if (field.getAttribute("aria-invalid") === "true") renderFieldError(field, fieldError(field));
  }
  showResult(result.dataset.state);
}

for (const button of languageButtons) {
  button.addEventListener("click", () => {
    setLanguage(button.dataset.language);
    try {
      localStorage.setItem(languageKey, language);
    } catch {
      // The toggle still works when the browser disallows storage.
    }
  });
}

for (const button of form.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    const sample = samples[button.dataset.example];
    for (const field of fields) {
      field.value = sample[field.name];
      renderFieldError(field);
    }
    showResult("idle");
  });
}

form.addEventListener("input", (event) => {
  if (event.target.getAttribute("aria-invalid") === "true") {
    renderFieldError(event.target, fieldError(event.target));
  }
  if (result.dataset.state !== "idle") showResult("idle");
});

form.addEventListener("reset", () => {
  for (const field of fields) renderFieldError(field);
  showResult("idle");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (controls.disabled) return;

  for (const field of fields) renderFieldError(field, fieldError(field));
  const firstInvalid = form.querySelector('[aria-invalid="true"]');
  if (firstInvalid) {
    firstInvalid.focus();
    return;
  }

  const measurements = Object.fromEntries(fields.map((field) => [field.name, field.valueAsNumber]));
  controls.disabled = true;
  showResult("pending");

  let outcome = "error";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(measurements),
      signal: AbortSignal.timeout(10000),
    });
    if (response.ok) {
      const prediction = await response.json();
      outcome = riskLabels[prediction.PredictedRisk] ?? "error";
    }
  } catch {
    // Keep the form values available for a retry when the request fails.
  } finally {
    controls.disabled = false;
    showResult(outcome);
  }
});

try {
  if (localStorage.getItem(languageKey) === "zh-CN") language = "zh-CN";
} catch {
  // Use English when language preferences cannot be read.
}
setLanguage(language);
