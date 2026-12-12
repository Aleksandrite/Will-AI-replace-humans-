const $ = id => document.getElementById(id);
const groups = [
  ["Навыки и технологии", [48,25,5,13,16,2,7,18,27,32,38,39]],
  ["Условия труда", [4,6,8,11,12,14,19,23,29,30,33,34]],
  ["Способности и интересы", [9,10,20,36,43,49]],
  ["Ответственность и общение", [3,15,17,21,24,26,28,31,35,40,41,44,47]],
  ["Опыт и образование", [1,22,37,42,45,46,50]]
];
const interests = ["Не указан", "Практический", "Исследовательский", "Творческий", "Социальный", "Предпринимательский", "Работа с данными и процедурами"];
const percent = n => (100*n).toLocaleString("ru-RU", {maximumFractionDigits:1})+"%";
let specs, revision = 0;
async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw Error("Не удалось загрузить данные. Проверьте соединение.");
  return r.json();
}
function showError(e) {
  $("error").hidden = false;
  $("error").textContent = e.message;
}
function makeField(spec) {
  const label = document.createElement("label");
  const category = spec.name === "f49";
  label.className = "field";
  const description = document.createElement("div");
  description.textContent = spec.label;
  const meta = document.createElement("span");
  meta.textContent = spec.name+" · "+spec.min+"–"+spec.max+" "+spec.unit;
  description.append(meta);
  const control = document.createElement(category ? "select" : "input");
  control.id = spec.name;
  if (category) {
    control.add(new Option("Нет данных", ""));
    interests.forEach((v,i) => control.add(new Option(i+" · "+v, i)));
  } else {
    Object.assign(control, {type:"number",min:spec.min,max:spec.max,step:"any",placeholder:"—"});
  }
  label.append(description,control);
  return label;
}
function resetResult() {
  revision++;
  const count = specs.filter(s => $(s.name).value !== "").length;
  $("filled").textContent = count+" из 50";
  $("error").hidden = $("missing").hidden = $("badge").hidden = true;
  $("percent").textContent = "—";
  document.querySelector(".progress").setAttribute("stroke-dasharray", "0 100");
  $("interpretation").textContent = "Заполните профиль и нажмите «Рассчитать».";
}
async function setProfile() {
  const value = $("profile").value;
  const id = ++revision;
  const x = value === "" ? [] : (await get("/api/profiles/"+value)).x;
  if (id !== revision) return;
  specs.forEach((s,i) => $(s.name).value = x[i] ?? "");
  $("origin").textContent = value === "" ? "Введите известные характеристики профессии." :
    (+value < 3 ? "Условный пример. Значения можно изменить." : "Профессия из обучающей выборки. Значения можно изменить.");
  resetResult();
  if (value !== "") await calculate(false);
}
async function calculate(scroll) {
  const id = ++revision;
  const input = Object.fromEntries(specs.map(s => {
    const v = $(s.name).value;
    return [s.name, v === "" ? null : Number(v)];
  }));
  const r = await fetch("/api/predict", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(input)});
  const data = await r.json();
  if (id !== revision) return;
  if (!r.ok) throw Error(data.error || "Проверьте значения полей.");
  $("badge").hidden = false;
  $("error").hidden = true;
  $("badge").textContent = "Класс "+data.job_at_risk;
  $("percent").textContent = percent(data.probability);
  document.querySelector(".progress").setAttribute("stroke-dasharray", (100*data.probability)+" 100");
  $("interpretation").textContent = data.job_at_risk ?
    "По оценке модели, ИИ может существенно ускорить как минимум половину задач с учётом их весов." :
    "По оценке модели, ИИ может существенно ускорить менее половины задач с учётом их весов.";
  $("missing").hidden = !data.imputed.length;
  $("missing").textContent = "Пропусков заполнено автоматически: "+data.imputed.length+". Оценка по неполным данным менее надёжна.";
  if (scroll && matchMedia("(max-width:850px)").matches) $("answer").scrollIntoView();
}
async function init() {
  const [schema, profiles] = await Promise.all([get("/api/schema"), get("/api/profiles")]);
  specs = schema.features;
  const version = schema.version || "v1";
  const name = version === "v1" ? "Логистическая регрессия" : "Метод опорных векторов";
  $("modelName").textContent = name + " (" + version + ")";
  $("cut").textContent = "Модель " + version + ". Белая отметка обозначает порог класса 1 ("+percent(schema.threshold)+").";
  $("threshold").setAttribute("transform","rotate("+(180*schema.threshold-90)+" 160 153)");
  const sample = document.createElement("optgroup"), real = document.createElement("optgroup");
  sample.label="Условные примеры"; real.label="Профессии из train.csv";
  profiles.forEach(p => (p.index < 3 ? sample : real).append(new Option(p.title, p.index)));
  $("profile").append(sample);
  if (real.children.length) $("profile").append(real);
  groups.forEach(([title, indices],i) => {
    const block = document.createElement("details");
    block.open = i === 0;
    const summary = document.createElement("summary");
    summary.innerHTML = title+" <small>"+indices.length+"</small>";
    block.append(summary, ...indices.map(index=>makeField(specs[index-1])));
    $("fields").append(block);
  });
  $("fields").addEventListener("input", () => {
    $("profile").value = "";
    $("origin").textContent = "Вы изменили исходные значения.";
    resetResult();
  });
  $("profile").onchange = () => setProfile().catch(showError);
  $("clear").onclick = () => { $("profile").value = ""; setProfile().catch(showError); };
  $("form").addEventListener("invalid", e => e.target.closest("details").open = true, true);
  $("form").onsubmit = e => { e.preventDefault(); calculate(true).catch(showError); };
  const narrow = matchMedia("(max-width:850px)");
  const side = document.querySelector("aside");
  function placeResult() {
    if (narrow.matches) $("fields").before(side);
    else $("form").after(side);
  }
  narrow.addEventListener("change", placeResult);
  placeResult();
  $("profile").value = "2";
  await setProfile();
}
init().catch(showError);
