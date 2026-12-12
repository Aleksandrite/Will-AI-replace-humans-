using System.IO.Compression;
using System.Text.Json;

namespace Risk.Core;

public record Prediction(int Class, double Probability);

public interface IClassifier
{
    double Threshold { get; }
    Prediction Predict(double?[] raw);
}

public record Model(Transform Transform, double[] Coefficients, Boost[] Forests, double TreeWeight, double Threshold)
    : IClassifier
{
    internal static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-Math.Clamp(z, -40, 40)));

    public Prediction Predict(double?[] raw)
    {
        var x = Transform.Apply(raw);
        double p = 0;
        if (TreeWeight < 1) p += (1 - TreeWeight) * Logistic.Probability(Coefficients, x);
        if (TreeWeight > 0) p += TreeWeight * Forests.Average(f => f.Probability(x));
        return new Prediction(p >= Threshold ? 1 : 0, p);
    }

    public void Save(string file)
    {
        using var stream = File.Create(file);
        using var gzip = new GZipStream(stream, CompressionLevel.SmallestSize);
        JsonSerializer.Serialize(gzip, this);
    }

    public static Model Load(string file)
    {
        using var stream = File.OpenRead(file);
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        return JsonSerializer.Deserialize<Model>(gzip) ?? throw new InvalidDataException("Пустая модель.");
    }
}

public static class Logistic
{
    internal static double Probability(double[] weights, double[] x)
    {
        double z = weights[^1];
        for (int j = 0; j < x.Length; j++) z += x[j] * weights[j];
        return Model.Sigmoid(z);
    }

    // Градиентный спуск для средней log-loss с L2. Смещение не штрафуем.
    public static double[] Fit(double[][] matrix, int[] y, double penalty = .02)
    {
        int d = matrix[0].Length;
        var weights = new double[d + 1];
        var gradient = new double[d + 1];
        for (int step = 0; step < 450; step++)
        {
            Array.Clear(gradient);
            for (int i = 0; i < y.Length; i++)
            {
                double error = Probability(weights, matrix[i]) - y[i];
                for (int j = 0; j < d; j++) gradient[j] += error * matrix[i][j];
                gradient[d] += error;
            }
            for (int j = 0; j <= d; j++)
                weights[j] -= .35 * (gradient[j] / y.Length + (j < d ? penalty * weights[j] : 0));
        }
        return weights;
    }
}

public record Node(int Column, double Value, Node? Left = null, Node? Right = null)
{
    public double Eval(double[] x) => Column < 0 ? Value :
        (x[Column] <= Value ? Left! : Right!).Eval(x);
}

// Для каждой итерации строим дерево по остаткам логистической функции потерь.
// В листьях используем шаг Ньютона с регуляризацией. Столбцы сортируем один раз.
public record Boost(double Bias, Node[] Trees)
{
    public double Probability(double[] x) => Model.Sigmoid(Bias + Trees.Sum(t => t.Eval(x)));

    public static Boost Fit(double[][] x, int[] labels, int seed)
    {
        const int rounds = 135, minLeaf = 10;
        const double learningRate = .065, lambda = 2;
        var random = new Random(seed);
        int n = labels.Length, d = x[0].Length;
        var columns = Enumerable.Range(0, d).ToArray();
        var order = columns.Select(j => Enumerable.Range(0, n).OrderBy(i => x[i][j]).ToArray()).ToArray();
        double bias = Math.Log((double)labels.Sum() / (n - labels.Sum()));
        var scores = Enumerable.Repeat(bias, n).ToArray();
        var residual = new double[n];
        var curvature = new double[n];
        var group = new int[n];
        var trees = new Node[rounds];
        for (int round = 0; round < rounds; round++)
        {
            for (int i = 0; i < n; i++)
            {
                double p = Model.Sigmoid(scores[i]);
                residual[i] = labels[i] - p;
                curvature[i] = p * (1 - p);
                group[i] = random.NextDouble() < .85 ? 1 : 0;
            }
            trees[round] = Grow(1, 3);
            for (int i = 0; i < n; i++) scores[i] += trees[round].Eval(x[i]);
        }
        return new Boost(bias, trees);

        Node Grow(int id, int depth)
        {
            double g = 0, h = 0;
            int count = 0;
            for (int i = 0; i < n; i++)
                if (group[i] == id) { g += residual[i]; h += curvature[i]; count++; }

            Node Leaf() => new(-1, learningRate * g / (h + lambda));
            if (depth == 0 || count < 2 * minLeaf) return Leaf();
            random.Shuffle(columns);
            int best = -1;
            double bestGain = g * g / (h + lambda), cut = 0;
            for (int col = 0; col < (d * 2 + 2) / 3; col++)
            {
                int j = columns[col], left = 0;
                double gl = 0, hl = 0, previous = 0;
                foreach (int i in order[j])
                {
                    if (group[i] != id) continue;
                    double v = x[i][j];
                    if (left >= minLeaf && previous < v)
                    {
                        double gain = gl * gl / (hl + lambda) + (g - gl) * (g - gl) / (h - hl + lambda);
                        if (gain > bestGain)
                        {
                            best = j;
                            bestGain = gain;
                            cut = (previous + v) / 2;
                        }
                    }
                    previous = v;
                    gl += residual[i];
                    hl += curvature[i];
                    if (++left > count - minLeaf) break;
                }
            }
            if (best < 0) return Leaf();
            for (int i = 0; i < n; i++)
                if (group[i] == id) group[i] = 2 * id + (x[i][best] <= cut ? 0 : 1);
            return new Node(best, cut, Grow(2 * id, depth - 1), Grow(2 * id + 1, depth - 1));
        }
    }
}
