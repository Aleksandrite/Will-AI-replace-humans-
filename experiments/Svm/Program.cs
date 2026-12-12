using Risk.Core;
using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Data.Prepare();
var train = Data.Read("data/train.csv", true);
if (args.Contains("--robustness"))
{
    var runs = Robustness.Compare(train, Data.Schema());
    Robustness.Save(runs);
    foreach (var group in runs.GroupBy(r => r.Split))
        Console.WriteLine($"{group.Key}   v3 {group.Average(r => r.V3):F5}   v4 {group.Average(r => r.V4):F5}   " +
            $"усреднение {group.Average(r => r.Subsample):F5}   голосование {group.Average(r => r.Vote):F5}");
    return;
}
var test = Data.Read("data/test.csv", false);
if (train.Select(r => r.Id).Intersect(test.Select(r => r.Id)).Any()) throw new InvalidDataException("Общие id");
var schema = Data.Schema();
if (args.Contains("--profile"))
{
    var study = ProfileExperiment.Compare(train, schema);
    foreach (var g in study.Scores.GroupBy(s => s.Split))
    {
        Console.WriteLine($"{g.Key}   v3 {g.Average(s => s.V3):F6}   v5 {g.Average(s => s.V5):F6}   v5r {g.Average(s => s.V5R):F6}");
        Console.WriteLine($"Побед над v3   v5 {g.Count(s => s.V5 > s.V3)}   v5r {g.Count(s => s.V5R > s.V3)} из {g.Count()}");
    }
    ProfileExperiment.Export(study, test);
    var stability = ProfileExperiment.Stability(study, train, test, schema);
    File.WriteAllLines("stability_v5.csv", stability);
    foreach (string line in stability) Console.WriteLine(line);
    return;
}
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
