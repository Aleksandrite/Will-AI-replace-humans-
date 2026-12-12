namespace Risk.Core;

public record SvmRun(int Seed, double V2, double V3);
public record SvmComparison(SvmRun[] Scores, Svm Second, Svm Third);

public static class SvmExperiment
{
    // Одинаковые блоки для двух вариантов, test не участвует в обучении и калибровке.
    public static SvmComparison Compare(Row[] train, Feature[] schema)
    {
        var scores = new List<SvmRun>();
        var decisions = new[] { new double[train.Length], new double[train.Length] };
        const int repeats = 12;
        foreach (int seed in Enumerable.Range(5200, repeats))
        {
            var folds = Experiment.Split(train, seed);
            var trials = new[] { new Trial[train.Length], new Trial[train.Length] };
            Parallel.For(0, Experiment.Folds, f =>
            {
                var fitting = train.Where((r, i) => folds[i] != f).ToArray();
                var transform = Transform.Fit(fitting, true);
                for (int v = 0; v <= 1; v++)
                {
                    var model = Svm.Fit(fitting, transform, schema, v + 2);
                    for (int i = 0; i < train.Length; i++)
                    {
                        if (folds[i] != f) continue;
                        var r = train[i];
                        double raw = model.Decision(r.X);
                        decisions[v][i] += raw / repeats;
                        // Сравниваем только классы, без использования калибровки.
                        trials[v][i] = new Trial(r.Id, f + 1, r.Y, raw >= model.Cut ? 1 : 0);
                    }
                }
            });
            scores.Add(new SvmRun(seed, Metrics.Of(trials[0]).Macro, Metrics.Of(trials[1]).Macro));
        }
        var full = Transform.Fit(train, true);
        var labels = train.Select(r => r.Y).ToArray();
        Svm Finish(int v) => Svm.Fit(train, full, schema, v).Calibrate(decisions[v - 2], labels);
        return new SvmComparison(scores.ToArray(), Finish(2), Finish(3));
    }

    public static void Export(SvmComparison comparison, Row[] test)
    {
        Directory.CreateDirectory("artifacts");
        File.WriteAllLines("validation_svm.csv", comparison.Scores
            .Select(r => FormattableString.Invariant($"{r.Seed},{r.V2:F8},{r.V3:F8}"))
            .Prepend("seed,v2_macro_f1,v3_macro_f1"));
        foreach (var model in new[] { comparison.Second, comparison.Third })
        {
            string path = $"artifacts/svm_v{model.Version}.json.gz";
            model.Save(path);
            var loaded = Svm.Load(path);
            if (!test.All(r => loaded.Predict(r.X) == model.Predict(r.X)))
                throw new InvalidDataException("Прогноз после загрузки модели изменился.");
            Data.WriteSubmission(test, loaded, $"submission_v{model.Version}.csv");
        }
    }
}
