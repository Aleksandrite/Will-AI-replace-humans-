namespace Risk.Core;

public record ProfileRun(string Split, int Seed, double V3, double V5, double V5R);
public record ProfileStudy(ProfileRun[] Scores, Svm Baseline, Svm V5, Svm V5R);

/// <summary>Сравнение фиксированных моделей. Параметры всех преобразований оцениваются внутри блока.</summary>
public static class ProfileExperiment
{
    private const int Repeats = 20;
    public const int Seed = 31600;

    private static Svm[] Train(Row[] rows, Feature[] schema)
    {
        var transform = Transform.Fit(rows, true);
        return [Svm.Fit(rows, transform, schema, 3),
                Svm.Fit(rows, transform, schema, 5, 1),
                Svm.Fit(rows, transform, schema, 5, .25)];
    }

    public static ProfileStudy Compare(Row[] train, Feature[] schema)
    {
        var scores = new List<ProfileRun>();
        var decisions = new double[3, train.Length];
        foreach (bool grouped in new[] { false, true })
            foreach (int seed in Enumerable.Range(Seed, Repeats))
            {
                var folds = grouped ? Robustness.GroupSplit(train, seed) : Experiment.Split(train, seed);
                var trials = Enumerable.Range(0, 3).Select(_ => new Trial[train.Length]).ToArray();
                Parallel.For(0, Experiment.Folds, f =>
                {
                    var fitting = train.Where((_, i) => folds[i] != f).ToArray();
                    var models = Train(fitting, schema);
                    for (int i = 0; i < train.Length; i++)
                    {
                        if (folds[i] != f) continue;
                        var row = train[i];
                        for (int v = 0; v < models.Length; v++)
                        {
                            double raw = models[v].Decision(row.X);
                            // Для калибровки берём только прогнозы стратифицированной серии.
                            if (!grouped) decisions[v, i] += raw / Repeats;
                            trials[v][i] = new(row.Id, f + 1, row.Y, raw >= 0 ? 1 : 0);
                        }
                    }
                });
                double Score(int v) => Metrics.Of(trials[v]).Macro;
                scores.Add(new(grouped ? "group" : "stratified", seed, Score(0), Score(1), Score(2)));
            }
        var full = Train(train, schema);
        var labels = train.Select(r => r.Y).ToArray();
        Svm Finish(int v) => full[v].Calibrate(Enumerable.Range(0, train.Length).Select(i => decisions[v, i]).ToArray(), labels);
        return new(scores.ToArray(), Finish(0), Finish(1), Finish(2));
    }

    public static void Export(ProfileStudy study, Row[] test)
    {
        Directory.CreateDirectory("artifacts");
        File.WriteAllLines("validation_v5.csv", study.Scores.Select(r =>
            FormattableString.Invariant($"{r.Split},{r.Seed},{r.V3:F8},{r.V5:F8},{r.V5R:F8}"))
            .Prepend("split,seed,v3_macro_f1,v5_macro_f1,v5r_macro_f1"));
        foreach (var (name, model) in new[] { ("v5", study.V5), ("v5r", study.V5R) })
        {
            string path = $"artifacts/svm_{name}.json.gz";
            model.Save(path);
            var restored = Svm.Load(path);
            if (!test.All(r => model.Predict(r.X) == restored.Predict(r.X)))
                throw new InvalidDataException("После загрузки SVM изменился прогноз.");
            string csv = $"submission_{name}.csv";
            Data.WriteSubmission(test, restored, csv);
            if (restored.Name == Svm.PrimaryName) File.Copy(csv, "submission.csv", overwrite: true);
        }
    }

    // Диагностика после выбора настроек. Оценки на test не влияют на обучение и выбор порога.
    public static string[] Stability(ProfileStudy study, Row[] train, Row[] test, Feature[] schema)
    {
        var full = new[] { study.Baseline, study.V5, study.V5R };
        var changed = test.Where(r => full.Select(m => m.Predict(r.X).Class).Distinct().Count() > 1).ToArray();
        const int repeats = 10;
        int fits = repeats * Experiment.Folds;
        var votes = new int[changed.Length, full.Length, fits];
        Parallel.For(0, fits, k =>
        {
            var folds = Experiment.Split(train, Seed + Repeats + k / Experiment.Folds);
            var models = Train(train.Where((_, i) => folds[i] != k % Experiment.Folds).ToArray(), schema);
            for (int i = 0; i < changed.Length; i++)
                for (int j = 0; j < models.Length; j++)
                    votes[i, j, k] = models[j].Decision(changed[i].X) >= 0 ? 1 : 0;
        });
        var report = new List<string> { "id,model,job_at_risk,probability,threshold,matching_fits,total_fits" };
        string[] names = ["v3", "v5", "v5r"];
        for (int i = 0; i < changed.Length; i++)
            for (int j = 0; j < full.Length; j++)
            {
                var pred = full[j].Predict(changed[i].X);
                int support = Enumerable.Range(0, fits).Count(k => votes[i, j, k] == pred.Class);
                report.Add(FormattableString.Invariant($"{changed[i].Id},{names[j]},{pred.Class},{pred.Probability:F6},{full[j].Threshold:F6},{support},{fits}"));
            }
        return report.ToArray();
    }
}
