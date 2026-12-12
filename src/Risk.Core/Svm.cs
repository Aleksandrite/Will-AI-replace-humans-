using System.IO.Compression;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Risk.Core;

/// <summary>SVM с квадратичным штрафом, без свободного члена. Для v2–v4 C = 0,5. Для v5 и v6 штраф хранится вместе с профилем.</summary>
public record Svm(Transform Transform, int Version, double[][] Centers, double[] Weights,
    int[] Ratings, int[] Skills, double Slope, double Intercept) : IClassifier
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public RelativeProfile? Profile { get; init; }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int[]? WorkContext { get; init; }

    [JsonIgnore]
    public string Name => (Version, Profile?.Cost) switch
    {
        (6, .25) => "v6r",
        (6, 1) => "v6",
        (5, .25) => "v5r",
        (5, 1) => "v5",
        (2 or 3 or 4, null) => $"v{Version}",
        _ => throw new InvalidDataException("Проверьте параметры версии SVM.")
    };

    // Дополнительный вес у знаний, способностей, навыков и рабочей среды.
    private static readonly string[] SkillNames = [
        "f02", "f07", "f09", "f10", "f13", "f16", "f20", "f25",
        "f27", "f28", "f32", "f38", "f39", "f40", "f43"
    ];

    // Доли ответов о режиме, условиях и повторяемости работы.
    private static readonly string[] ContextNames = [
        "f06", "f08", "f11", "f14", "f17", "f19", "f23", "f26", "f31", "f33", "f34"
    ];

    public double Cut => Version == 2 ? Math.Log(.45 / .55) / 3 : 0;
    public double Threshold => Model.Sigmoid(Slope * Cut + Intercept);

    static double[] Vector(Transform transform, double?[] raw)
    {
        var x = transform.Apply(raw);
        for (int j = 0; j < x.Length; j++) x[j] = Math.Clamp(x[j], -3, 3);
        return x;
    }

    private static double Distance(double[] a, double[] b, int[] indices)
    {
        double sum = 0;
        foreach (int i in indices)
        {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum / indices.Length;
    }

    private double Kernel(double[] a, double[] b)
    {
        double sum = 0;
        int width = a.Length - (Profile?.Abilities.Length ?? 0);
        for (int j = 0; j < width; j++)
        {
            double diff = a[j] - b[j];
            sum += diff * diff;
        }
        // Ядро v2 и формула нормировки оставлены для воспроизводимости.
        if (Version == 2) return Math.Exp(-.3 * sum / a.Length);
        double full = Math.Exp(-.32 * sum / width);
        double skills = Distance(a, b, Skills);
        if (Profile is { } profile)
        {
            double relative = 0;
            for (int j = width; j < a.Length; j++)
            {
                double d = a[j] - b[j];
                relative += d * d;
            }
            relative /= profile.Abilities.Length;
            double similarity = .35 * full + .15 * Math.Exp(-.50 * skills)
                 + .35 * Math.Exp(-.95 * relative)
                 + .15 * Math.Exp(-.55 * Distance(a, b, profile.Tasks));
            if (Version == 5) return similarity;
            if (WorkContext is not { Length: > 0 }) throw new InvalidDataException("Нет признаков условий труда.");
            return .8 * similarity + .2 * Math.Exp(-.25 * Distance(a, b, WorkContext));
        }
        double ratings = Math.Exp(-.60 * Distance(a, b, Ratings));
        if (Version == 3)
            return .50 * full + .25 * Math.Exp(-.50 * skills) + .25 * ratings;

        // Ядро Лапласа учитывает средний модуль разности по 15 шкалам.
        // В отличие от квадрата, модуль меньше выделяет крупные расхождения.
        double absolute = 0;
        foreach (int i in Skills) absolute += Math.Abs(a[i] - b[i]);
        double laplace = Math.Exp(-.55 * absolute / Skills.Length);
        return .75 * (.50 * full + .40 * Math.Exp(-.45 * skills) + .10 * ratings)
             + .25 * laplace;
    }

    public double Decision(double?[] raw)
    {
        double[] x = Vector(Transform, raw);
        if (Profile != null) x = Profile.Extend(x);
        double value = 0;
        for (int i = 0; i < Centers.Length; i++)
            value += Weights[i] * Kernel(x, Centers[i]);
        return value;
    }

    public Prediction Predict(double?[] raw)
    {
        if (Slope <= 0) throw new InvalidOperationException("Сначала выполните калибровку SVM.");
        double score = Decision(raw);
        return new(score >= Cut ? 1 : 0, Model.Sigmoid(Slope * score + Intercept));
    }

    public static Svm Fit(Row[] rows, Transform transform, Feature[] schema, int version, double profileCost = 1.0)
    {
        if (version is not (2 or 3 or 4 or 5 or 6)) throw new ArgumentOutOfRangeException(nameof(version));
        if (version >= 5 && profileCost is not (1.0 or .25))
            throw new ArgumentOutOfRangeException(nameof(profileCost));
        var selected = transform.Selected();
        var ratings = schema.Where(f => f.Unit == "баллы").Select(f => f.Name).ToHashSet();
        int[] Indices(IEnumerable<string> names) => Enumerable.Range(0, selected.Length)
            .Where(i => names.Contains(selected[i])).ToArray();
        int n = rows.Length;
        var centers = rows.Select(r => Vector(transform, r.X)).ToArray();
        var profile = version >= 5 ? RelativeProfile.Fit(transform, centers, profileCost) : null;
        if (profile != null) centers = centers.Select(profile.Extend).ToArray();
        var weights = new double[n];
        var model = new Svm(transform, version, centers, weights, Indices(ratings), Indices(SkillNames), 0, 0)
        {
            Profile = profile,
            WorkContext = version == 6 ? Indices(ContextNames) : null
        };
        if (model.Ratings.Length == 0 || model.Skills.Length == 0)
            throw new InvalidDataException("После отбора не осталось признаков нужной группы.");
        var kernel = new double[n][];
        for (int i = 0; i < n; i++)
        {
            kernel[i] = new double[n];
            for (int j = 0; j <= i; j++)
                kernel[i][j] = kernel[j][i] = model.Kernel(centers[i], centers[j]);
        }
        // Покоординатная оптимизация двойственной задачи. В weights храним alpha_i * y_i.
        var scores = new double[n];
        var random = new Random(2026);
        var order = Enumerable.Range(0, n).ToArray();
        double cost = profile?.Cost ?? .5;
        for (int step = 0; step < 250; step++)
        {
            random.Shuffle(order);
            double diff = 0;
            foreach (int i in order)
            {
                double y = 2 * rows[i].Y - 1;
                double next = y * Math.Max(0, (1 - y * (scores[i] - weights[i])) / (1 + .5 / cost));
                double delta = next - weights[i];
                if (delta == 0) continue;
                weights[i] = next;
                diff = Math.Max(diff, Math.Abs(delta));
                for (int j = 0; j < n; j++) scores[j] += delta * kernel[i][j];
            }
            if (diff < 1e-6) break;
        }
        var support = Enumerable.Range(0, n).Where(i => weights[i] != 0).ToArray();
        return model with
        {
            Centers = support.Select(i => centers[i]).ToArray(),
            Weights = support.Select(i => weights[i]).ToArray()
        };
    }

    // Калибровка только по прогнозам для отложенных строк train.
    // Монотонная функция переводит оценку и её порог в одну шкалу вероятности.
    public Svm Calibrate(double[] heldOut, int[] labels)
    {
        var weights = Logistic.Fit(heldOut.Select(s => new[] { s }).ToArray(), labels, .001);
        if (weights[0] <= 0 || weights.Any(w => !double.IsFinite(w)))
            throw new InvalidDataException("Некорректная калибровка.");
        return this with { Slope = weights[0], Intercept = weights[1] };
    }

    public void Save(string path)
    {
        using var output = new GZipStream(File.Create(path), CompressionLevel.Optimal);
        JsonSerializer.Serialize(output, this);
    }

    public static Svm Load(string path)
    {
        using var file = new GZipStream(File.OpenRead(path), CompressionMode.Decompress);
        return JsonSerializer.Deserialize<Svm>(file) ?? throw new InvalidDataException("Пустая модель SVM.");
    }
}
