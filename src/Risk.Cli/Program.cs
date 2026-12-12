using Risk.Core;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Data.Prepare();
var test = Data.Read("data/test.csv", false);
if (args.Contains("--predict"))
{
    var model = Svm.Load("artifacts/svm_v6.json.gz");
    if (model.Name != "v6") throw new InvalidDataException("Проверьте версию модели.");
    Data.WriteSubmission(test, model, "submission.csv");
    Console.WriteLine($"В submission.csv записано {test.Length} прогнозов {model.Name}.");
    return;
}
var train = Data.Read("data/train.csv", true);
if (train.Select(r => r.Id).Intersect(test.Select(r => r.Id)).Any()) throw new InvalidDataException("Общие id.");
var results = Experiment.Compare(train);
foreach (var r in results)
{
    Console.WriteLine($"{r.Name}   {r.Macro:F6}, Brier {r.Brier:F6}   {r.First.Overall}");
    Console.WriteLine(string.Join("  ", r.Runs.Select(f => f.Overall.Macro.ToString("F4"))));
}

var best = Experiment.Select(results);
Console.WriteLine($"После настройки: {best.Name}, порог {best.First.Cut}, Macro-F1 {best.Macro:F6}");
if (args.Contains("--nested")) Console.WriteLine(Experiment.Nested(train).Overall);
var final = Experiment.Fit(train, best.First);
Directory.CreateDirectory("artifacts");
final.Save("artifacts/model.json.gz");
Data.WriteSubmission(test, final, "submission_v1.csv");
Console.WriteLine($"{best.Name}, {final.Transform.Columns.Length} признаков. В submission_v1.csv записано {test.Length} прогнозов.");
Console.WriteLine("Класс 1: " + test.Count(r => final.Predict(r.X).Class == 1));
