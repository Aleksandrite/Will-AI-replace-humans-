namespace Risk.Core;

public record Trial(int Id, int Fold, int Actual, double Probability, double Cut = .5)
{
    public int Predicted => Probability >= Cut ? 1 : 0;
}

public record Metrics(int TN, int FP, int FN, int TP, double Brier)
{
    public double F0 => F1(TN, FP + FN);
    public double F1Positive => F1(TP, FP + FN);
    public double Macro => (F0 + F1Positive) / 2;
    static double F1(int correct, int errors) => 2.0 * correct / Math.Max(1, 2 * correct + errors);
    public static Metrics Of(IEnumerable<Trial> items)
    {
        var rows = items.ToArray();
        int Count(int a, int b) => rows.Count(r => r.Actual == a && r.Predicted == b);
        return new(Count(0,0), Count(0,1), Count(1,0), Count(1,1),
            rows.Average(r => Math.Pow(r.Probability - r.Actual, 2)));
    }
}

public record Result(string Name, Trial[] Trials, double? Penalty = null, double Cut = .5)
{
    public Metrics Overall => Metrics.Of(Trials);
    public double[] ByFold => Trials.GroupBy(t => t.Fold).OrderBy(g => g.Key)
        .Select(g => Metrics.Of(g).Macro).ToArray();
}

public static class Experiment
{
    public const int Seed = 2026, Folds = 5;
    public static readonly double[] Cuts = [.4, .425, .45, .475, .5, .525, .55, .575, .6];
    public const string Baseline = "Логистическая регрессия", Trees = "Градиентный бустинг", Blend = "Ансамбль";

    public static int[] Split(Row[] rows, int seed = Seed)
    {
        var random = new Random(seed);
        var folds = new int[rows.Length];
        foreach (int label in new[] { 0, 1 })
        {
            var indices = Enumerable.Range(0, rows.Length).Where(i => rows[i].Y == label).ToArray();
            if (indices.Length < Folds) throw new ArgumentException("Слишком мало примеров класса.");
            random.Shuffle(indices);
            for (int i = 0; i < indices.Length; i++) folds[indices[i]] = i % Folds;
        }
        return folds;
    }

    public static readonly double[] Penalties = [.002, .005, .01, .02, .05, .1];

    static Model Train(Transform transform, double[][] x, int[] y, string name, int seed, double? penalty)
    {
        double weight = name switch { Trees => 1, Blend => .65, _ => 0 };
        var logistic = weight < 1 ? Logistic.Fit(x, y, penalty ?? .02) : [];
        var forest = new Boost[weight > 0 ? 4 : 0];
        Parallel.For(0, forest.Length, i => forest[i] = Boost.Fit(x, y, seed + i));
        return new Model(transform, logistic, forest, weight, .5);
    }

    public static Model Fit(Row[] rows, Result choice, int seed = Seed)
    {
        var t = Transform.Fit(rows, choice.Name != Baseline);
        return Train(t, rows.Select(r => t.Apply(r.X)).ToArray(), rows.Select(r => r.Y).ToArray(),
            choice.Name, seed, choice.Penalty) with { Threshold = choice.Cut };
    }

    public static Result[] Evaluate(Row[] train, int seed = Seed)
    {
        var folds = Split(train, seed);
        Result Make(string name, double? penalty = null) => new(name, new Trial[train.Length], penalty);
        var linear = Penalties.Select(l => Make(FormattableString.Invariant($"Новые признаки, L2 = {l}"), l)).ToArray();
        var simple = Make(Baseline);
        var trees = Make(Trees);
        var blend = Make(Blend);
        for (int f = 0; f < Folds; f++)
        {
            var learn = train.Where((_, i) => folds[i] != f).ToArray();
            var valid = Enumerable.Range(0, train.Length).Where(i => folds[i] == f).ToArray();
            void Score(Model model, Result result)
            {
                foreach (int i in valid)
                    result.Trials[i] = new Trial(train[i].Id, f + 1, train[i].Y, model.Predict(train[i].X).Probability);
            }
            Score(Fit(learn, simple, seed), simple);
            var t = Transform.Fit(learn, true);
            var x = learn.Select(r => t.Apply(r.X)).ToArray();
            var y = learn.Select(r => r.Y).ToArray();
            var ensemble = Train(t, x, y, Blend, seed, null);
            Score(ensemble with { TreeWeight = 1 }, trees);
            Score(ensemble, blend);
            Parallel.ForEach(linear, r => Score(Train(t, x, y, r.Name, seed, r.Penalty), r));
        }
        return [simple, .. linear, trees, blend];
    }

    public static Comparison[] Compare(Row[] train)
    {
        var runs = Enumerable.Range(Seed, 3).SelectMany(seed => Evaluate(train, seed));
        return runs.GroupBy(r => r.Name).Select(g => new Comparison(g.ToArray())).ToArray();
    }

    public static Comparison Tune(Comparison comparison)
    {
        return Cuts.Select(c => new Comparison(comparison.Runs.Select(run => run with
        {
            Cut = c,
            Trials = run.Trials.Select(t => t with { Cut = c }).ToArray()
        }).ToArray())).OrderByDescending(r => r.Macro).ThenBy(r => Math.Abs(r.First.Cut - .5)).First();
    }

    public static Comparison Select(Comparison[] results) => results.Select(Tune)
        .OrderByDescending(r => r.Macro).ThenBy(r => r.Brier).First();

    // Проверяем всю процедуру выбора модели и порога на независимых внешних блоках.
    public static Result Nested(Row[] rows)
    {
        var folds = Split(rows, Seed + 100);
        var trials = new Trial[rows.Length];
        for (int f = 0; f < Folds; f++)
        {
            var learn = rows.Where((_, i) => folds[i] != f).ToArray();
            var choice = Select(Compare(learn)).First;
            var model = Fit(learn, choice);
            for (int i = 0; i < rows.Length; i++)
                if (folds[i] == f)
                    trials[i] = new Trial(rows[i].Id, f + 1, rows[i].Y, model.Predict(rows[i].X).Probability, choice.Cut);
        }
        return new Result("Вложенная проверка", trials);
    }
}

public record Comparison(Result[] Runs)
{
    public Result First => Runs[0];
    public string Name => First.Name;
    public double Macro => Runs.Average(r => r.Overall.Macro);
    public double Brier => Runs.Average(r => r.Overall.Brier);
}
