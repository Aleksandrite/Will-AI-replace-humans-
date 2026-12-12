using System.Globalization;

namespace Risk.Core;

public record ProfileRun(string Split, int Seed, Dictionary<string, Metrics> Results);

public record ProfileStudy(int Version, ProfileRun[] Scores, Dictionary<string, Svm> Models,
    Dictionary<string, Trial[]> FirstSplit)
{
    public IEnumerable<string> Summary()
    {
        foreach (var group in Scores.GroupBy(r => r.Split))
        {
            string baseline = Version == 5 ? "v3" : "v5r";
            foreach (string model in Models.Keys)
            {
                double avg = group.Average(r => r.Results[model].Macro);
                int wins = group.Count(r => r.Results[model].Macro > r.Results[baseline].Macro);
                int ties = group.Count(r => r.Results[model].Macro == r.Results[baseline].Macro);
                string result = model == baseline ? "ориентир" : $"побед {wins}, ничьих {ties} из {group.Count()}";
                yield return $"{group.Key,-11} {model,-4} Macro-F1 {avg:F6}   {result}";
            }
        }
    }
}

/// <summary>Сравнение фиксированных моделей. Параметры всех преобразований оцениваются внутри блока.</summary>
public static class ProfileExperiment
{
    private const int Repeats = 20;
    private static int FirstSeed(int version) => version switch
    {
        5 => 31600,
        6 => 42600,
        _ => throw new ArgumentOutOfRangeException(nameof(version))
    };

    private static Svm[] Train(Row[] rows, Feature[] schema, int version)
    {
        var transform = Transform.Fit(rows, true);
        Svm Fit(int v, double cost = 1) => Svm.Fit(rows, transform, schema, v, cost);
        // Пара v5/v6 изолирует эффект нового ядра при C = 1, пара v5r/v6r при C = 0,25.
        return version == 5
            ? [Fit(3), Fit(5), Fit(5, .25)]
            : [Fit(5, .25), Fit(5), Fit(6, .25), Fit(6)];
    }

    public static ProfileStudy Compare(Row[] train, Feature[] schema, int version = 5)
    {
        int start = FirstSeed(version);
        var scores = new List<ProfileRun>();
        var first = new Dictionary<string, Trial[]>();
        var full = Train(train, schema, version);
        var decisions = new double[full.Length, train.Length];
        foreach (bool grouped in new[] { false, true })
            foreach (int seed in Enumerable.Range(start, Repeats))
            {
                var folds = grouped ? Robustness.GroupSplit(train, seed) : Experiment.Split(train, seed);
                var trials = full.Select(_ => new Trial[train.Length]).ToArray();
                Parallel.For(0, Experiment.Folds, f =>
                {
                    var fitting = train.Where((_, i) => folds[i] != f).ToArray();
                    var models = Train(fitting, schema, version);
                    for (int i = 0; i < train.Length; i++)
                    {
                        if (folds[i] != f) continue;
                        var row = train[i];
                        for (int v = 0; v < models.Length; v++)
                        {
                            double raw = models[v].Decision(row.X);
                            if (!grouped) decisions[v, i] += raw / Repeats;
                            // Для Macro-F1 и матрицы ошибок калибровка не нужна.
                            trials[v][i] = new(row.Id, f + 1, row.Y, raw >= 0 ? 1 : 0);
                        }
                    }
                });
                var results = new Dictionary<string, Metrics>();
                for (int v = 0; v < full.Length; v++)
                {
                    results.Add(full[v].Name, Metrics.Of(trials[v]));
                    if (!grouped && seed == start) first.Add(full[v].Name, trials[v]);
                }
                scores.Add(new(grouped ? "group" : "stratified", seed, results));
            }
        var labels = train.Select(r => r.Y).ToArray();
        // Калибровка только для сервиса, после проверки классов на всех разбиениях.
        var models = full.Select((svm, v) => svm.Calibrate(
            Enumerable.Range(0, train.Length).Select(i => decisions[v, i]).ToArray(), labels));
        return new(version, scores.ToArray(), models.ToDictionary(m => m.Name), first);
    }

    public static void Export(ProfileStudy study, Row[] test)
    {
        Directory.CreateDirectory("artifacts");
        string prefix = $"v{study.Version}";
        var names = study.Models.Keys.ToArray();
        var report = study.Scores.Select(r => $"{r.Split},{r.Seed}," + string.Join(',',
            names.Select(n => r.Results[n].Macro.ToString("F8", CultureInfo.InvariantCulture))));
        File.WriteAllLines($"validation_{prefix}.csv",
            report.Prepend("split,seed," + string.Join(',', names.Select(n => n + "_macro_f1"))));
        foreach (var (name, model) in study.Models.Where(pair => pair.Value.Version == study.Version))
        {
            string path = $"artifacts/svm_{name}.json.gz";
            model.Save(path);
            var restored = Svm.Load(path);
            if (!test.All(r => model.Predict(r.X) == restored.Predict(r.X)))
                throw new InvalidDataException("После загрузки SVM изменился прогноз.");
            Data.WriteSubmission(test, restored, $"submission_{name}.csv");
        }
        if (study.Version == 6) File.Copy("submission_v6.csv", "submission.csv", overwrite: true);
    }

    // Диагностика после выбора настроек. Оценки на test не влияют на обучение и выбор порога.
    public static string[] Stability(ProfileStudy study, Row[] train, Row[] test, Feature[] schema)
    {
        var full = study.Models.Values.ToArray();
        var changed = test.Where(r => full.Select(m => m.Predict(r.X).Class).Distinct().Count() > 1).ToArray();
        const int repeats = 10;
        int fits = repeats * Experiment.Folds;
        var votes = new int[changed.Length, full.Length, fits];
        Parallel.For(0, fits, k =>
        {
            var folds = Experiment.Split(train, FirstSeed(study.Version) + Repeats + k / Experiment.Folds);
            var models = Train(train.Where((_, i) => folds[i] != k % Experiment.Folds).ToArray(), schema, study.Version);
            for (int i = 0; i < changed.Length; i++)
                for (int j = 0; j < models.Length; j++)
                    votes[i, j, k] = models[j].Decision(changed[i].X) >= 0 ? 1 : 0;
        });
        var report = new List<string> { "id,model,job_at_risk,probability,threshold,matching_fits,total_fits" };
        for (int i = 0; i < changed.Length; i++)
            for (int j = 0; j < full.Length; j++)
            {
                var pred = full[j].Predict(changed[i].X);
                int support = Enumerable.Range(0, fits).Count(k => votes[i, j, k] == pred.Class);
                report.Add(FormattableString.Invariant($"{changed[i].Id},{full[j].Name},{pred.Class},{pred.Probability:F6},{full[j].Threshold:F6},{support},{fits}"));
            }
        return report.ToArray();
    }
}
