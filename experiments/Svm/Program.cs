using Risk.Core;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Data.Prepare();
var train = Data.Read("data/train.csv", true);
var test = Data.Read("data/test.csv", false);
if (train.Select(r => r.Id).Intersect(test.Select(r => r.Id)).Any()) throw new InvalidDataException("Общие id");
var comparison = SvmExperiment.Compare(train, Data.Schema());
foreach (var r in comparison.Scores) Console.WriteLine($"{r.Seed}   v2 {r.V2:F5}   v3 {r.V3:F5}");
Console.WriteLine($"Средний Macro-F1   v2 {comparison.Scores.Average(r => r.V2):F5}   v3 {comparison.Scores.Average(r => r.V3):F5}");
SvmExperiment.Export(comparison, test);
foreach (var model in new[] { comparison.Second, comparison.Third })
    Console.WriteLine($"v{model.Version}   порог {model.Threshold:F5}, класс 1 у {test.Count(r => model.Predict(r.X).Class == 1)} профессий");
Console.WriteLine($"Разных прогнозов: {test.Count(r => comparison.Second.Predict(r.X).Class != comparison.Third.Predict(r.X).Class)}");
