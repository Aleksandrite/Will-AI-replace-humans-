namespace Risk.Core;

public record RobustnessRun(string Split, int Seed, double V3, double V4, double Subsample, double Vote);

/// <summary>Проверка устойчивости на train без доступа к test или прогнозам Kaggle.</summary>
public static class Robustness
{
    // Одинаковый тип интересов и целые части трёх шкал. Пропуски получают отдельный код.
    public static (int, int, int, int) Profile(Row row)
    {
        int Bin(int column) => (int)(row.X[column - 1] ?? -1);
        return (Bin(49), Bin(4), Bin(9), Bin(48));
    }

    public static int[] GroupSplit(Row[] train, int seed)
    {
        var random = new Random(seed);
        var groups = Enumerable.Range(0, train.Length).GroupBy(i => Profile(train[i])).ToArray();
        if (groups.Length < Experiment.Folds) throw new InvalidDataException("Слишком мало групп.");
        random.Shuffle(groups);
        int[] sizes = new int[Experiment.Folds], folds = new int[train.Length];
        foreach (var group in groups)
        {
            int fold = Array.IndexOf(sizes, sizes.Min());
            foreach (int i in group)
            {
                folds[i] = fold;
                sizes[fold]++;
            }
        }
        return folds;
    }

    private static RobustnessRun Evaluate(Row[] train, Feature[] schema, bool grouped, int seed)
    {
        var folds = grouped ? GroupSplit(train, seed) : Experiment.Split(train, seed);
        var trials = Enumerable.Range(0, 4).Select(_ => new Trial[train.Length]).ToArray();
        Parallel.For(0, Experiment.Folds, f =>
        {
            var fit = train.Where((_, i) => folds[i] != f).ToArray();
            var transform = Transform.Fit(fit, true);
            var v3 = Svm.Fit(fit, transform, schema, 3);
            var v4 = Svm.Fit(fit, transform, schema, 4);
            var inner = Experiment.Split(fit, 8041);
            var subsample = Enumerable.Range(0, Experiment.Folds).Select(part =>
            {
                var rows = fit.Where((_, i) => inner[i] != part).ToArray();
                return Svm.Fit(rows, Transform.Fit(rows, true), schema, 3);
            }).ToArray();
            var regression = Experiment.Fit(fit, new Result("v1", [], .002, .40));
            var boost = Experiment.Fit(fit, new Result(Experiment.Trees, [], Cut: .45));

            for (int i = 0; i < train.Length; i++)
            {
                if (folds[i] != f) continue;
                var row = train[i];
                var x = row.X;
                Trial Class(bool positive) => new(row.Id, f + 1, row.Y, positive ? 1 : 0);
                bool positive = v3.Decision(x) >= 0;
                trials[0][i] = Class(positive);
                trials[1][i] = Class(v4.Decision(x) >= 0);
                trials[2][i] = Class(subsample.Average(m => m.Decision(x)) >= 0);
                trials[3][i] = Class((positive ? 1 : 0) + regression.Predict(x).Class + boost.Predict(x).Class >= 2);
            }
        });
        double Score(int i) => Metrics.Of(trials[i]).Macro;
        return new(grouped ? "group" : "stratified", seed, Score(0), Score(1), Score(2), Score(3));
    }

    public static RobustnessRun[] Compare(Row[] train, Feature[] schema) =>
        (from grouped in new[] { false, true }
         from seed in Enumerable.Range(8100, 10)
         select Evaluate(train, schema, grouped, seed)).ToArray();

    public static void Save(RobustnessRun[] runs) =>
        File.WriteAllLines("validation_robustness.csv", runs.Select(r =>
            FormattableString.Invariant($"{r.Split},{r.Seed},{r.V3:F8},{r.V4:F8},{r.Subsample:F8},{r.Vote:F8}"))
            .Prepend("split,seed,v3_macro_f1,v4_macro_f1,subsample_macro_f1,vote_macro_f1"));
}
