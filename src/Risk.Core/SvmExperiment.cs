namespace Risk.Core;

public record SvmRun(int Seed, double Previous, double Candidate);
public record SvmComparison(SvmRun[] Scores, Svm Previous, Svm Candidate);

public static class SvmExperiment
{
    // Одинаковые блоки для двух вариантов, test не участвует в обучении и калибровке.
    public static SvmComparison Compare(Row[] train, Feature[] schema, int candidateVersion = 3)
    {
        var (firstSeed, repeats) = candidateVersion switch
        {
            3 => (5200, 12),
            4 => (6400, 20),
            _ => throw new ArgumentOutOfRangeException(nameof(candidateVersion))
        };
        int previousVersion = candidateVersion - 1;
        var scores = new List<SvmRun>();
        var decisions = new[] { new double[train.Length], new double[train.Length] };
        foreach (int seed in Enumerable.Range(firstSeed, repeats))
        {
            var folds = Experiment.Split(train, seed);
            var trials = new[] { new Trial[train.Length], new Trial[train.Length] };
            Parallel.For(0, Experiment.Folds, f =>
            {
                var fitting = train.Where((r, i) => folds[i] != f).ToArray();
                var transform = Transform.Fit(fitting, true);
                for (int v = 0; v <= 1; v++)
                {
                    var model = Svm.Fit(fitting, transform, schema, previousVersion + v);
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
        Svm Finish(int v) => Svm.Fit(train, full, schema, v).Calibrate(decisions[v - previousVersion], labels);
        return new SvmComparison(scores.ToArray(), Finish(previousVersion), Finish(candidateVersion));
    }

    public static void Export(SvmComparison comparison, Row[] test)
    {
        Directory.CreateDirectory("artifacts");
        int current = comparison.Candidate.Version;
        string report = current == 3 ? "validation_svm.csv" : $"validation_v{current}.csv";
        File.WriteAllLines(report, comparison.Scores
            .Select(r => FormattableString.Invariant($"{r.Seed},{r.Previous:F8},{r.Candidate:F8}"))
            .Prepend($"seed,v{current - 1}_macro_f1,v{current}_macro_f1"));
        // Оставляем калибровку v3 на первоначальных 12 разбиениях.
        if (current == 3) SaveAndCheck(comparison.Previous, test);
        SaveAndCheck(comparison.Candidate, test);
    }

    private static void SaveAndCheck(Svm model, Row[] test)
    {
        string path = $"artifacts/svm_v{model.Version}.json.gz";
        model.Save(path);
        var loaded = Svm.Load(path);
        if (!test.All(r => loaded.Predict(r.X) == model.Predict(r.X)))
            throw new InvalidDataException("Прогноз после загрузки модели изменился.");
        string csv = $"submission_v{model.Version}.csv";
        Data.WriteSubmission(test, loaded, csv);
        // В итоговый файл попадает только выбранная для соревнования версия.
        if (model.Version == 3) File.Copy(csv, "submission.csv", overwrite: true);
    }
}
