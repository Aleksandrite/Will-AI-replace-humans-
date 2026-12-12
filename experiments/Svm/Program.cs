using Risk.Core;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Data.Prepare();
var train = Data.Read("data/train.csv", true);
var test = Data.Read("data/test.csv", false);
if (train.Select(r => r.Id).Intersect(test.Select(r => r.Id)).Any()) throw new InvalidDataException("Общие id");
var schema = Data.Schema();
foreach (var version in new[] { 3, 4 })
{
    var comparison = SvmExperiment.Compare(train, schema, version);
    var scores = comparison.Scores;
    var previous = comparison.Previous;
    var candidate = comparison.Candidate;
    Console.WriteLine($"Версии v{previous.Version} и v{candidate.Version}");
    foreach (var r in scores) Console.WriteLine($"{r.Seed}   {r.Previous:F5}   {r.Candidate:F5}");
    Console.WriteLine($"Средний Macro-F1   {scores.Average(r => r.Previous):F5}   {scores.Average(r => r.Candidate):F5}");
    Console.WriteLine($"Побед v{version}   {scores.Count(r => r.Candidate > r.Previous)} из {scores.Length}");
    SvmExperiment.Export(comparison, test);
    Console.WriteLine($"Изменилось прогнозов   {test.Count(r => previous.Predict(r.X).Class != candidate.Predict(r.X).Class)}");
}
foreach (int version in new[] { 2, 3, 4 })
{
    var model = Svm.Load($"artifacts/svm_v{version}.json.gz");
    Console.WriteLine($"v{version}   порог {model.Threshold:F5}, класс 1 у {test.Count(r => model.Predict(r.X).Class == 1)} профессий");
}
