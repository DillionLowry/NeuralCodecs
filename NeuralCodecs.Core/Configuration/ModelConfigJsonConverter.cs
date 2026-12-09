using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Core.Configuration
{
    /// <summary>
    /// Provides JSON conversion functionality for model configuration classes that implement IModelConfig.
    /// </summary>
    /// <typeparam name="TModelConfig">The type of model configuration to convert.</typeparam>
    public class ModelConfigJsonConverter<TModelConfig> : JsonConverter<TModelConfig> where TModelConfig : IModelConfig
    {
        /// <summary>
        /// Reads JSON and converts it to a TModelConfig instance.
        /// </summary>
        /// <param name="reader">Reader to read JSON from</param>
        /// <param name="typeToConvert">Type to convert</param>
        /// <param name="options">Parsing options</param>
        /// <returns>The converted TModelConfig value</returns>
        public override TModelConfig? Read(
            ref Utf8JsonReader reader,
            Type typeToConvert,
            JsonSerializerOptions options)
        {
            if (reader.TokenType != JsonTokenType.StartObject)
            {
                throw new JsonException("Expected start of object");
            }

            using var jsonDoc = JsonDocument.ParseValue(ref reader);
            var root = jsonDoc.RootElement;

            // Create new options without this converter to avoid infinite recursion
            var newOptions = new JsonSerializerOptions(options);
            newOptions.Converters.Remove(this);

            // Deserialize to the concrete type
            return JsonSerializer.Deserialize<TModelConfig>(
                root.GetRawText(),
                newOptions);
        }

        /// <summary>
        /// Writes a value as JSON.
        /// </summary>
        /// <param name="writer">Writer to write JSON to</param>
        /// <param name="value">Value to convert</param>
        /// <param name="options">Serialization options</param>
        public override void Write(
            Utf8JsonWriter writer,
            TModelConfig value,
            JsonSerializerOptions options)
        {
            JsonSerializer.Serialize(writer, value, options);
        }
    }
}