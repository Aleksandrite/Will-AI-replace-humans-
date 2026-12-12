namespace Risk.Core;

public record Transform(double[] Fill, double[] Low, double[] High, int[] Columns, double[] Mean, double[] Scale)
{
    public static readonly string[] Extra = ["digital", "manual", "remote", "office", "missing"];
    public static readonly string[] Names = Data.Names.Where(n => n != "f49")
        .Concat(Enumerable.Range(0, 7).Select(k => $"ria_{k}")).Concat(Extra).ToArray();
    public string[] Selected() => Columns.Select(i => Names[i]).ToArray();

    public static double Quantile(double[] sorted, double p)
    {
        double index = (sorted.Length - 1) * p;
        int left = (int)index;
        return sorted[left] + (sorted[(int)Math.Ceiling(index)] - sorted[left]) * (index - left);
    }

    public static Transform Fit(Row[] train, bool engineered)
    {
        var fill = new double[Data.Count];
        var low = new double[Data.Count];
        var high = new double[Data.Count];
        for (int i = 0; i < Data.Count; i++)
        {
            var values = train.Select(r => r.X[i]).OfType<double>().Order().ToArray();
            if (values.Length == 0) throw new InvalidDataException($"Пустой столбец {Data.Names[i]}.");
            fill[i] = i == Data.Category ? values.GroupBy(x => x).MaxBy(g => g.Count())!.Key : Quantile(values, .5);
            low[i] = Quantile(values, .01);
            high[i] = Quantile(values, .99);
        }
        var initial = new Transform(fill, low, high, [], [], []);
        var matrix = train.Select(r => initial.Expand(r.X)).ToArray();
        var columns = new List<int>();
        var means = new List<double>();
        var scales = new List<double>();
        int count = engineered ? Names.Length : Names.Length - Extra.Length;
        for (int j = 0; j < count; j++)
        {
            double mean = matrix.Average(x => x[j]);
            double sd = Math.Sqrt(matrix.Average(x => Math.Pow(x[j] - mean, 2)));
            if (sd < 1e-8) continue;
            // Убираем почти дублирующие столбцы. Сохраняем первый в фиксированном порядке.
            bool redundant = false;
            for (int k = 0; k < columns.Count; k++)
            {
                double cov = matrix.Average(x => (x[columns[k]] - means[k]) * (x[j] - mean));
                if (Math.Abs(cov) > .98 * sd * scales[k]) { redundant = true; break; }
            }
            if (redundant) continue;
            columns.Add(j);
            means.Add(mean);
            scales.Add(sd);
        }
        return new Transform(fill, low, high, columns.ToArray(), means.ToArray(), scales.ToArray());
    }

    double[] Expand(double?[] raw)
    {
        if (raw.Length != Data.Count) throw new ArgumentException("Ожидается 50 признаков.");
        double[] x = new double[Data.Count];
        for (int i = 0; i < x.Length; i++)
        {
            double v = raw[i] ?? Fill[i];
            x[i] = i == Data.Category ? v : Math.Clamp(v, Low[i], High[i]);
        }
        var values = new List<double>(Names.Length);
        for (int i = 0; i < x.Length; i++) if (i != Data.Category) values.Add(x[i]);
        for (int k = 0; k <= 6; k++) values.Add(x[Data.Category] == k ? 1 : 0);

        double digital = (x[47] - 1) / 4;                          // работа с компьютером
        double manual = ((x[8] - 1) / 4 + (x[37] - 1) / 4 + x[26] / 7) / 3;
        values.Add(digital * (x[24] - 1) / 4);                    // программирование
        values.Add(manual);                                       // ручные операции
        values.Add(digital * (5 - x[3]) / 4);                     // невысокая физическая близость
        values.Add((x[13] + x[32] + x[33]) / 300);                // условия среды
        values.Add(raw.Count(v => v == null));
        return values.ToArray();
    }

    public double[] Apply(double?[] raw)
    {
        var values = Expand(raw);
        var result = new double[Columns.Length];
        for (int i = 0; i < result.Length; i++) result[i] = (values[Columns[i]] - Mean[i]) / Scale[i];
        return result;
    }
}
