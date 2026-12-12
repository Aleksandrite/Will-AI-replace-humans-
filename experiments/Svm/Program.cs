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
if (args.Contains("--profile") || args.Contains("--context"))
{
    int version = args.Contains("--context") ? 6 : 5;
    var study = ProfileExperiment.Compare(train, schema, version);
    foreach (var line in study.Summary()) Console.WriteLine(line);
    if (version == 6)
    {
        var metrics = study.Scores[0].Results["v6"];
        Console.WriteLine($"seed {study.Scores[0].Seed}   TN={metrics.TN} FP={metrics.FP} FN={metrics.FN} TP={metrics.TP}");
    }
    ProfileExperiment.Export(study, test);
    var stability = ProfileExperiment.Stability(study, train, test, schema);
    File.WriteAllLines($"stability_v{version}.csv", stability);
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
