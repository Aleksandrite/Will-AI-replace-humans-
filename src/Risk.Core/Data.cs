using System.Globalization;
using System.IO.Compression;

namespace Risk.Core;

public record Feature(string Name, string Label, int Min, int Max, string Unit)
{
    public bool Valid(double value) => double.IsFinite(value) && value >= Min && value <= Max
        && (Name != "f49" || double.IsInteger(value));
}

public record Row(int Id, double?[] X, int? Label)
{
    public int Y => Label ?? throw new InvalidOperationException("Для обучения нужны метки train.");
}

public static class Data
{
    public const int Count = 50;
    public const int Category = 48; // индекс f49 с нуля
    public static readonly string[] Names = Enumerable.Range(1, Count).Select(i => $"f{i:00}").ToArray();

    public static Feature[] Schema(string dictionary = "data/README.md")
    {
        var labels = File.ReadLines(dictionary).Where(line => line.StartsWith("| `f"))
            .Select(line => line.Split('|')).ToDictionary(s => s[1].Trim(' ', '`'), s => s[2].Trim());
        return Names.Select((name, i) =>
        {
            var (min, max, unit) = (i + 1) switch
            {
                2 or 7 or 13 or 16 or 18 or 20 or 27 or 32 => (0, 7, "баллы"),
                3 or 4 or 5 or 9 or 10 or 25 or 28 or 35 or 36 or 38 or 39 or 43 or 47 or 48 => (1, 5, "баллы"),
                40 => (1, 7, "баллы"),
                49 => (0, 6, "код"),
                _ => (0, 100, "%")
            };
            return new Feature(name, labels[name], min, max, unit);
        }).ToArray();
    }

    // Читаем только известные имена, не распаковывая произвольные пути из архива.
    public static void Prepare(string? archive = null)
    {
        archive ??= File.Exists("will-ai-replace-humans.zip")
            ? "will-ai-replace-humans.zip"
            : "will-ai-replace-humans (1).zip";
        if (!File.Exists(archive)) return;
        Directory.CreateDirectory("data");
        using var zip = ZipFile.OpenRead(archive);
        foreach (var name in new[] { "train.csv", "test.csv", "sample_submission.csv", "Occupation ID Mapping.csv" })
        {
            string path = Path.Combine("data", name);
            if (!File.Exists(path)) zip.GetEntry(name)?.ExtractToFile(path);
        }
    }

    static IEnumerable<string[]> NumericCsv(string file, string header)
    {
        if (!File.Exists(file))
            throw new FileNotFoundException($"Не найден {file}. Поместите архив соревнования в корень проекта.");
        using var reader = File.OpenText(file);
        if (reader.ReadLine() != header) throw new InvalidDataException($"Неверная шапка {file}.");
        int n = header.Split(',').Length;
        var seen = new HashSet<int>();
        while (reader.ReadLine() is { } line)
        {
            var fields = line.Split(',');
            if (fields.Length != n || !int.TryParse(fields[0], out int id) || !seen.Add(id))
                throw new InvalidDataException($"Ошибка столбцов или повтор id в {file}, строка {seen.Count + 2}.");
            yield return fields;
        }
        if (seen.Count == 0) throw new InvalidDataException($"Таблица {file} пуста.");
    }

    public static Row[] Read(string file, bool train, Feature[]? schema = null)
    {
        var features = schema ?? Schema();
        string header = "id," + string.Join(',', Names) + (train ? ",job_at_risk" : "");
        return NumericCsv(file, header).Select(row =>
        {
            var x = new double?[Count];
            for (int i = 0; i < Count; i++)
            {
                if (row[i + 1] == "") continue;
                if (!double.TryParse(row[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double v)
                    || !features[i].Valid(v))
                    throw new InvalidDataException($"id {row[0]}, {Names[i]} вне шкалы.");
                x[i] = v;
            }
            if (train && row[^1] is not ("0" or "1")) throw new InvalidDataException("Недопустимый класс.");
            return new Row(int.Parse(row[0]), x, train ? int.Parse(row[^1]) : null);
        }).ToArray();
    }

    public static Dictionary<int,string> Occupations(string file = "data/Occupation ID Mapping.csv")
    {
        if (!File.Exists(file)) return new();
        return File.ReadLines(file).Skip(1).Select(line => line.Split(',', 2))
            .ToDictionary(s => int.Parse(s[0]), s => s[1].Trim('"').Replace("\"\"", "\""));
    }

    public static void WriteSubmission(Row[] test, IClassifier model, string output,
        string sample = "data/sample_submission.csv")
    {
        const string header = "id,job_at_risk";
        var labels = test.ToDictionary(r => r.Id, r => model.Predict(r.X).Class);
        var ids = NumericCsv(sample, header).Select(s => int.Parse(s[0])).ToArray();
        if (!labels.Keys.ToHashSet().SetEquals(ids)) throw new InvalidDataException("Наборы id не совпадают.");
        File.WriteAllLines(output, ids.Select(id => $"{id},{labels[id]}").Prepend(header));
    }
}
