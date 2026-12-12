using Risk.Core;
using System.Text.Json;

int count = 0;
void Check(bool ok, string description)
{
    if (!ok) throw new Exception($"Ошибка: {description}");
    Console.WriteLine($"OK  {description}");
    count++;
}

var schema = Data.Schema();
bool Accept(string json)
{
    using var body = JsonDocument.Parse(json);
    return Input.TryRead(body.RootElement, schema, out _, out _);
}

Check(schema.Length == 50 && schema[48].Max == 6 && schema[49].Max == 100, "Шкалы признаков");
var fields = schema.ToDictionary(f => f.Name, f => (double?)f.Min);
var minimal = JsonSerializer.Serialize(fields);
Check(Accept(minimal), "Нижние границы допустимы");
Check(Accept(JsonSerializer.Serialize(schema.ToDictionary(f=>f.Name, f=>f.Max))), "Верхние границы допустимы");
Check(!Accept(minimal.Insert(1, "\"f01\":1,")) && !Accept(minimal.Insert(1, "\"id\":12,")), "Дубли и лишние ключи");
Check(!Accept("[]") && !Accept("{}") && !Accept("{\"f48\":3}"), "Объект ровно с 50 полями");
Check(!Accept(minimal.Replace("\"f01\":0", "\"f01\":\"0\"")), "Числа в строках запрещены");
fields["f49"] = 2.5;
Check(!Accept(JsonSerializer.Serialize(fields)), "Категория должна быть целой");
fields["f49"] = 7;
Check(!Accept(JsonSerializer.Serialize(fields)), "Неизвестный код");
fields["f49"] = null;
Check(Accept(JsonSerializer.Serialize(fields)), "Явный пропуск");
fields["f48"] = 5.01;
Check(!Accept(JsonSerializer.Serialize(fields)), "Выход за границу");
foreach (var key in fields.Keys) fields[key] = null;
Check(!Accept(JsonSerializer.Serialize(fields)), "Полностью пустой запрос");

var metrics = Metrics.Of([new(1,1,0,.1), new(2,1,1,.5), new(3,1,0,.6), new(4,1,0,.2)]);
Check(metrics.TN == 2 && metrics.FP == 1 && metrics.FN == 0 && metrics.TP == 1 &&
      Math.Abs(metrics.Macro - (.8 + 2.0/3) / 2) < 1e-10, "Матрица ошибок и Macro-F1");
Check(new Trial(1,1,0,.4,.4).Predicted == 1, "Включительная граница класса");

var model = Model.Load("artifacts/model.json.gz");
var initial = model.Predict(schema.Select(f=>(double?)f.Min).ToArray());
Check(initial.Probability is >= 0 and <= 1 && initial.Class == (initial.Probability >= model.Threshold ? 1 : 0),
    "Сохранённая модель и порог");
var final = Svm.Load("artifacts/svm_v6.json.gz");
Check(final.Name == "v6" && final is { Version: 6, Slope: > 0, Threshold: > 0 and < 1 },
    "Основная модель v6 доступна без данных конкурса");
Check(final.WorkContext is { Length: 11 } && final.WorkContext.Distinct().Count() == 11 &&
    final.WorkContext.All(j => schema.Single(f => f.Name == final.Transform.Selected()[j]).Unit == "%"),
    "Ядро v6 использует 11 различных долей ответов");
var lines = File.ReadAllLines("submission.csv");
Check(lines.SequenceEqual(File.ReadLines("submission_v6.csv")), "Финальный файл совпадает с v6");
var pairs = lines.Skip(1).Select(line=>line.Split(',')).ToArray();
Check(lines[0]=="id,job_at_risk" && pairs.Length==175 && pairs.All(p=>p.Length==2 && int.TryParse(p[0],out _) &&
      p[1] is "0" or "1") && pairs.Select(p=>p[0]).Distinct().Count()==175, "Формат submission.csv");

Data.Prepare();
if (File.Exists("data/train.csv"))
{
    var train = Data.Read("data/train.csv", true);
    var test = Data.Read("data/test.csv", false);
    Check(train.Length == 699 && test.Length == 175 && !train.Select(r=>r.Id).Intersect(test.Select(r=>r.Id)).Any(),
        "Размеры и непересечение выборок");
    var folds = Experiment.Split(train);
    Check(folds.SequenceEqual(Experiment.Split(train)), "Воспроизводимость разбиения");
    foreach (var label in new[] {0, 1})
    {
        var sizes = train.Zip(folds).Where(p=>p.First.Y == label).GroupBy(p=>p.Second).Select(g=>g.Count()).ToArray();
        Check(sizes.Length == Experiment.Folds && sizes.Max()-sizes.Min() <= 1, $"Стратификация класса {label}");
    }
    Check(train.Concat(test).All(r => model.Transform.Apply(r.X).All(double.IsFinite)), "Нет NaN после предобработки");
    Check(File.ReadLines("data/sample_submission.csv").Skip(1).Select(s=>s.Split(',')[0])
        .SequenceEqual(pairs.Select(p=>p[0])), "Порядок id шаблона");
    foreach (var seed in Enumerable.Range(8100, 10))
    {
        var grouped = Robustness.GroupSplit(train, seed);
        if (grouped.Distinct().Count() != Experiment.Folds ||
            train.Zip(grouped).GroupBy(pair => Robustness.Profile(pair.First))
                .Any(group => group.Select(p => p.Second).Distinct().Count() != 1))
            throw new Exception($"Разбиение по профилям некорректно для seed {seed}");
    }
    Check(Robustness.GroupSplit(train, 8100).SequenceEqual(Robustness.GroupSplit(train, 8100)),
        "Воспроизводимость групповой проверки и отсутствие пересечения групп");
    var v1Lines = File.ReadAllLines("submission_v1.csv");
    var expected = v1Lines.Skip(1).Select(line => line.Split(',')).ToDictionary(p=>int.Parse(p[0]), p=>int.Parse(p[1]));
    Check(test.All(r=>model.Predict(r.X).Class == expected[r.Id]), "Классы v1 совпадают с моделью для всех id");
    var temp = Directory.CreateTempSubdirectory("risk-check-");
    try
    {
        string output = Path.Combine(temp.FullName, "output.csv");
        Data.WriteSubmission(test.Reverse().ToArray(), model, output);
        Check(v1Lines.SequenceEqual(File.ReadLines(output)), "Порядок test не влияет на результат");
        foreach (string version in new[] { "v2", "v3", "v4", "v5", "v5r", "v6", "v6r" })
        {
            string pathSvm = $"artifacts/svm_{version}.json.gz";
            if (!File.Exists(pathSvm)) continue;
            var svm = Svm.Load(pathSvm);
            Check(svm.Name == version && svm.Threshold is > 0 and < 1, $"Версия и порог SVM {version}");
            if (svm.Version >= 5)
            {
                var profile = svm.Profile ?? throw new Exception("Пропущен относительный профиль.");
                Check(profile.Abilities.Length == 9 && profile.Tasks.Length == 8 &&
                    profile.Scales.All(s => double.IsFinite(s) && s > 0) &&
                    svm.Centers.All(x => x.Length == svm.Transform.Columns.Length + 9 && x.All(double.IsFinite)),
                    $"Масштабы и сохранённые векторы {version}");
            }
            Check(test.Select(r => svm.Predict(r.X)).All(p => p.Probability is >= 0 and <= 1 &&
                p.Class == (p.Probability >= svm.Threshold ? 1 : 0)), $"Согласованность вероятности и класса SVM {version}");
            Data.WriteSubmission(test.Reverse().ToArray(), svm, output);
            Check(File.ReadLines(output).SequenceEqual(File.ReadLines($"submission_{version}.csv")),
                $"Все id и прогнозы SVM {version} совпадают с CSV");
        }
        var transform = Transform.Fit(train, true);
        var refit = Svm.Fit(train, transform, schema, 6);
        Check(test.All(r => Math.Abs(refit.Decision(r.X) - final.Decision(r.X)) < 1e-10),
            "Повторное обучение v6 воспроизводит решающую функцию");
        Check(test.All(r => final.Predict(r.X).Class == (final.Decision(r.X) >= 0 ? 1 : 0)),
            "Калибровка v6 сохраняет классы");
        string wrong = Path.Combine(temp.FullName, "wrong.csv");
        File.WriteAllText(wrong, "id,job_at_risk\n1,0\n1,0\n");
        bool rejected = false;
        try { Data.WriteSubmission(test, model, output, wrong); }
        catch (InvalidDataException) { rejected = true; }
        Check(rejected, "Повтор id в шаблоне вызывает ошибку");
        string path = Path.Combine(temp.FullName, "model.json.gz");
        model.Save(path);
        var copy = Model.Load(path);
        Check(test.All(r => copy.Predict(r.X) == model.Predict(r.X)), "Сериализация сохраняет вероятности");
    }
    finally { temp.Delete(true); }
}
else Console.WriteLine("Без CSV выполнены только автономные проверки.");
Console.WriteLine($"Пройдено проверок: {count}");
