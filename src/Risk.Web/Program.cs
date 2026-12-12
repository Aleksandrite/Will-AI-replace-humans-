using Risk.Core;
using System.Text.Json;

var builder = WebApplication.CreateBuilder(args);
builder.WebHost.ConfigureKestrel(o => o.Limits.MaxRequestBodySize = 32 * 1024);
var app = builder.Build();
var version = app.Configuration["model"] ?? "v6";
IClassifier model = version switch
{
    "v1" => Model.Load(Path.Combine(AppContext.BaseDirectory, "model.json.gz")),
    "v2" or "v3" or "v4" or "v5" or "v5r" or "v6" or "v6r" => LoadSvm(version),
    _ => throw new ArgumentException("Для --model укажите v1, v2, v3, v4, v5, v5r, v6 или v6r.")
};

static Svm LoadSvm(string version)
{
    var path = Path.Combine(AppContext.BaseDirectory, $"svm_{version}.json.gz");
    if (!File.Exists(path))
    {
        var option = version switch
        {
            "v6" or "v6r" => " -- --context",
            "v5" or "v5r" => " -- --profile",
            _ => ""
        };
        throw new FileNotFoundException($"Запустите dotnet run -c Release --project experiments/Svm{option} из корня проекта и пересоберите сервис.", path);
    }
    var svm = Svm.Load(path);
    if (version != svm.Name || svm.Slope <= 0)
        throw new InvalidDataException("Проверьте версию и калибровку модели SVM.");
    return svm;
}

var schema = Data.Schema(Path.Combine(AppContext.BaseDirectory, "dictionary.md"));
var profiles = Examples.Create();
var data = Path.GetFullPath(Path.Combine(app.Environment.ContentRootPath, "../../data"));
var names = Data.Occupations(Path.Combine(data, "Occupation ID Mapping.csv"));
var trainPath = Path.Combine(data, "train.csv");
if (names.Count > 0 && File.Exists(trainPath))
{
    var train = Data.Read(trainPath, true, schema);
    profiles.AddRange(train.Where(r => names.ContainsKey(r.Id))
        .Select(r => new Example(names[r.Id], r.X)).OrderBy(p => p.Title));
}

app.UseDefaultFiles();
app.UseStaticFiles();
app.MapGet("/api/schema", () => Results.Ok(new { features = schema, threshold = model.Threshold, version }));
app.MapGet("/api/profiles", () => profiles.Select((p, index) => new { index, p.Title }));
app.MapGet("/api/profiles/{index:int}", (int index) =>
    index >= 0 && index < profiles.Count ? Results.Ok(profiles[index]) : Results.NotFound());
app.MapPost("/api/predict", (JsonElement body) =>
{
    if (!Input.TryRead(body, schema, out var x, out var error)) return Results.BadRequest(new { error });
    var prediction = model.Predict(x);
    return Results.Ok(new
    {
        job_at_risk = prediction.Class,
        probability = prediction.Probability,
        threshold = model.Threshold,
        version,
        imputed = Data.Names.Where((_, i) => x[i] == null),
        note = "Вероятность класса 1 для профессии. Использовать для решений об увольнении нельзя."
    });
});
app.Run();

record Example(string Title, double?[] X);

static class Examples
{
    // Условные профили для демонстрации без локальных данных соревнования.
    public static List<Example> Create() =>
    [
        new("Редактор", [15, 5.6, 2.8, 2.4, 4, 25, 3.2, 0, 1.2, 1, 50, 0, 5, 85, 20, 4.3, 5, 1, 0,
            1.7, 42, 0, 5, 25, 1.5, 10, 0, 2.8, 0, 4, 15, 3.2, 90, 97, 4.2, 3.8, 25, 1, 2.8, 4, 25, 40,
            3.2, 35, 18, 30, 3, 4.7, 3, 8]),
        new("Плотник", [24, 2, 2.7, 3.7, 2.3, 40, 2.4, 15, 4, 1.6, 5, 23, 1.4, 10, 17, 3, 2, 3, 15,
            3.2, 42, 0, 25, 21, 1, 13, 3, 1.8, 8, 15, 33, 2, 6, 28, 3.5, 3.3, 22, 3.4, 3.4, 4.2, 24, 35,
            2.1, 34, 17, 20, 3.3, 1.7, 1, 3]),
        new("Координатор мероприятий", [10, 4, 3.4, 3.6, 3.5, 18, 3, 8, 1.9, 1.2, 10, 8, 3.6, 60, 33, 4, 15, 1,
            17, 2.5, 38, 0, 25, 20, 1.3, 20, .5, 3.5, 5, 11, 25, 4, 55, 75, 4.1, 3.8, 35, 1.5, 3, 5, 24,
            22, 2.5, 15, 15, 22, 3.8, 4, 5, 15])
    ];
}
