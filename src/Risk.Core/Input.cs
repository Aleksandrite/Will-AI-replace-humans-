using System.Text.Json;

namespace Risk.Core;

public static class Input
{
    public static bool TryRead(JsonElement body, Feature[] schema, out double?[] x, out string error)
    {
        x = new double?[Data.Count];
        error = "Нужен JSON-объект с полями f01–f50. Для пропуска передайте null.";
        if (body.ValueKind != JsonValueKind.Object) return false;
        var seen = new HashSet<string>();
        foreach (var field in body.EnumerateObject())
        {
            int i = Array.IndexOf(Data.Names, field.Name);
            if (i < 0 || !seen.Add(field.Name))
            {
                error = $"Неизвестный или повторяющийся признак «{field.Name}».";
                return false;
            }
            if (field.Value.ValueKind == JsonValueKind.Null) continue;
            var spec = schema[i];
            if (field.Value.ValueKind != JsonValueKind.Number || !field.Value.TryGetDouble(out double v) || !spec.Valid(v))
            {
                error = i == Data.Category ? "f49 принимает только целые коды от 0 до 6."
                    : $"{field.Name} требует число от {spec.Min} до {spec.Max} ({spec.Unit}).";
                return false;
            }
            x[i] = v;
        }
        if (seen.Count != Data.Count) return false;
        if (x.All(v => v == null))
        {
            error = "Заполните хотя бы один признак.";
            return false;
        }
        error = "";
        return true;
    }
}
