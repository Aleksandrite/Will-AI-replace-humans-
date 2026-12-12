namespace Risk.Core;

/// <summary>Относительный уровень девяти способностей и навыков внутри профиля профессии.</summary>
public record RelativeProfile(double Cost, int[] Abilities, int[] Tasks, double[] Means, double[] Scales)
{
    public static RelativeProfile Fit(Transform transform, double[][] train, double cost)
    {
        string[] names = transform.Selected();
        int[] Columns(params string[] fields) =>
            Enumerable.Range(0, names.Length).Where(i => fields.Contains(names[i])).ToArray();
        int[] abilities = Columns("f07", "f09", "f10", "f20", "f25", "f27", "f38", "f39", "f43");
        int[] tasks = Columns("f03", "f04", "f05", "f18", "f35", "f36", "f47", "f48");
        if (abilities.Length < 2 || tasks.Length == 0)
            throw new InvalidDataException("Недостаточно столбцов для относительного профиля.");
        var means = new double[abilities.Length];
        var scales = new double[abilities.Length];
        var levels = train.Select(x => abilities.Average(i => x[i])).ToArray();
        for (int j = 0; j < abilities.Length; j++)
        {
            double[] deltas = train.Select((x, i) => x[abilities[j]] - levels[i]).ToArray();
            means[j] = deltas.Average();
            scales[j] = Math.Max(1e-5, Math.Sqrt(deltas.Average(d => Math.Pow(d - means[j], 2))));
        }
        return new(cost, abilities, tasks, means, scales);
    }

    // Первые столбцы — исходный стандартизованный вектор. В хвосте — отклонения от среднего по строке.
    public double[] Extend(double[] x)
    {
        double mean = Abilities.Average(i => x[i]);
        var extended = new double[x.Length + Abilities.Length];
        x.CopyTo(extended, 0);
        for (int j = 0; j < Abilities.Length; j++)
            extended[x.Length + j] = Math.Clamp((x[Abilities[j]] - mean - Means[j]) / Scales[j], -3, 3);
        return extended;
    }
}
