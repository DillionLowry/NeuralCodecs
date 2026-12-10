using System.Text;
using System.Text.RegularExpressions;
using System.Xml;
using System.Xml.Linq;

namespace NeuralCodecs.Core.Utils
{
    /// <summary>
    /// Handles SSML (Speech Synthesis Markup Language) parsing and processing.
    /// </summary>
    public class SSMLProcessor
    {
        private static readonly Regex SsmlPattern = new Regex(@"<\s*speak[^>]*>.*?<\s*/\s*speak\s*>",
            RegexOptions.Singleline | RegexOptions.Compiled | RegexOptions.IgnoreCase);

        /// <summary>
        /// Checks whether a string contains SSML markup.
        /// </summary>
        /// <param name="text">Text to check</param>
        /// <returns>True if SSML markup is present</returns>
        public bool IsSSML(string text)
        {
            if (string.IsNullOrEmpty(text))
                return false;

            return SsmlPattern.IsMatch(text);
        }

        /// <summary>
        /// Parses SSML and returns plain text with speech parameters.
        /// </summary>
        /// <param name="ssmlText">SSML text to parse</param>
        /// <returns>Plain text and the list of speech parameters</returns>
        public (string plainText, List<SpeechParameter> parameters) ParseSSML(string ssmlText)
        {
            if (string.IsNullOrEmpty(ssmlText) || !IsSSML(ssmlText))
                return (ssmlText, new List<SpeechParameter>());

            List<SpeechParameter> parameters = new List<SpeechParameter>();
            string plainText = ssmlText;

            try
            {
                // Load the SSML as XML
                XDocument doc = XDocument.Parse(ssmlText);
                XElement? speakElement = doc.Root;

                if (speakElement != null)
                {
                    // Extract global settings from the speak element
                    ExtractGlobalSettings(speakElement, parameters);

                    // Process the elements and build both plain text and parameters
                    plainText = ProcessElement(speakElement, 0, parameters);
                }
            }
            catch (XmlException ex)
            {
                System.Diagnostics.Trace.WriteLine($"Error parsing SSML: {ex.Message}");
                // Fall back to treating the input as plain text
                return (ssmlText, parameters);
            }

            return (plainText, parameters);
        }

        /// <summary>
        /// Extracts global settings from the speak element.
        /// </summary>
        /// <param name="speakElement">The speak XML element</param>
        /// <param name="parameters">Speech parameter list</param>
        private void ExtractGlobalSettings(XElement speakElement, List<SpeechParameter> parameters)
        {
            // Extract any global attributes like xml:lang
            string? language = speakElement.Attribute(XNamespace.Xml + "lang")?.Value;
            if (!string.IsNullOrEmpty(language))
            {
                parameters.Add(new SpeechParameter(
                    ParameterType.Language,
                    language,
                    0,
                    int.MaxValue
                ));
            }
        }

        /// <summary>
        /// Extracts plain text and speech parameters from an XML element and its children.
        /// </summary>
        /// <param name="element">XML element to process</param>
        /// <param name="currentPosition">Current character position in the output text</param>
        /// <param name="parameters">Speech parameter list to populate</param>
        /// <returns>Plain text from the element and its children</returns>
        private string ProcessElement(XElement element, int currentPosition, List<SpeechParameter> parameters)
        {
            StringBuilder plainText = new StringBuilder();

            // Process each child node
            foreach (XNode node in element.Nodes())
            {
                if (node is XText textNode)
                {
                    // For text nodes, just append the text
                    plainText.Append(textNode.Value);
                }
                else if (node is XElement childElement)
                {
                    int startPosition = currentPosition + plainText.Length;

                    // Process each type of SSML element
                    switch (childElement.Name.LocalName.ToLower())
                    {
                        case "break":
                            // Handle break elements - convert to visible pause marker
                            string strength = childElement.Attribute("strength")?.Value ?? "medium";
                            string? time = childElement.Attribute("time")?.Value;

                            string pauseText = GetPauseText(strength, time);
                            plainText.Append(pauseText);

                            parameters.Add(new SpeechParameter(
                                ParameterType.Pause,
                                ParseBreakDuration(strength, time),
                                startPosition,
                                startPosition + pauseText.Length
                            ));
                            break;

                        case "emphasis":
                            // Handle emphasis elements
                            string level = childElement.Attribute("level")?.Value ?? "moderate";
                            string childText = ProcessElement(childElement, startPosition, parameters);
                            plainText.Append(childText);

                            parameters.Add(new SpeechParameter(
                                ParameterType.Emphasis,
                                level,
                                startPosition,
                                startPosition + childText.Length
                            ));
                            break;

                        case "prosody":
                            // Handle prosody elements (rate, pitch, volume)
                            string? rate = childElement.Attribute("rate")?.Value;
                            string? pitch = childElement.Attribute("pitch")?.Value;
                            string? volume = childElement.Attribute("volume")?.Value;

                            string prosodyText = ProcessElement(childElement, startPosition, parameters);
                            plainText.Append(prosodyText);

                            if (!string.IsNullOrEmpty(rate))
                            {
                                parameters.Add(new SpeechParameter(
                                    ParameterType.Rate,
                                    rate,
                                    startPosition,
                                    startPosition + prosodyText.Length
                                ));
                            }

                            if (!string.IsNullOrEmpty(pitch))
                            {
                                parameters.Add(new SpeechParameter(
                                    ParameterType.Pitch,
                                    pitch,
                                    startPosition,
                                    startPosition + prosodyText.Length
                                ));
                            }

                            if (!string.IsNullOrEmpty(volume))
                            {
                                parameters.Add(new SpeechParameter(
                                    ParameterType.Volume,
                                    volume,
                                    startPosition,
                                    startPosition + prosodyText.Length
                                ));
                            }
                            break;

                        case "say-as":
                            // Handle say-as elements for special pronunciation
                            string interpretAs = childElement.Attribute("interpret-as")?.Value ?? "";
                            string format = childElement.Attribute("format")?.Value ?? "";
                            string sayAsText = childElement.Value;

                            // For say-as, we may need to transform the text based on interpret-as
                            string transformedText = TransformSayAs(sayAsText, interpretAs, format);
                            plainText.Append(transformedText);
                            break;

                        case "sub":
                            // Handle substitution elements
                            string? alias = childElement.Attribute("alias")?.Value;
                            if (!string.IsNullOrEmpty(alias))
                            {
                                plainText.Append(alias);
                            }
                            else
                            {
                                plainText.Append(childElement.Value);
                            }
                            break;

                        case "p":
                            // Handle paragraph - add a longer pause
                            string paragraphText = ProcessElement(childElement, startPosition, parameters);
                            plainText.Append(paragraphText);
                            plainText.Append(" <paragraph-break> ");
                            break;

                        case "s":
                            // Handle sentence - ensure proper pausing
                            string sentenceText = ProcessElement(childElement, startPosition, parameters);
                            plainText.Append(sentenceText);
                            if (!sentenceText.TrimEnd().EndsWith(".") &&
                                !sentenceText.TrimEnd().EndsWith("?") &&
                                !sentenceText.TrimEnd().EndsWith("!"))
                            {
                                plainText.Append(". ");
                            }
                            else
                            {
                                plainText.Append(" ");
                            }
                            break;

                        case "voice":
                            // Handle voice element (just extract the text for now)
                            plainText.Append(ProcessElement(childElement, startPosition, parameters));
                            break;

                        default:
                            // For any other elements, just process their content
                            plainText.Append(ProcessElement(childElement, startPosition, parameters));
                            break;
                    }
                }
            }

            return plainText.ToString();
        }

        /// <summary>
        /// Gets the visible pause text for a break strength and time.
        /// </summary>
        /// <param name="strength">Break strength</param>
        /// <param name="time">Break time</param>
        /// <returns>Visible pause marker</returns>
        private string GetPauseText(string strength, string? time)
        {
            if (!string.IsNullOrEmpty(time))
            {
                return " <pause> ";
            }

            return strength.ToLower() switch
            {
                "none" => "",
                "x-weak" => "",
                "weak" => " ",
                "medium" => " <pause> ",
                "strong" => " <pause> ",
                "x-strong" => " <pause> ",
                _ => " <pause> "
            };
        }

        /// <summary>
        /// Parses break duration from strength and time attributes.
        /// </summary>
        /// <param name="strength">Break strength</param>
        /// <param name="time">Break time</param>
        /// <returns>Pause duration in milliseconds</returns>
        private string ParseBreakDuration(string strength, string? time)
        {
            if (!string.IsNullOrEmpty(time))
            {
                // Try to parse time value (ms, s)
                if (time.EndsWith("ms"))
                {
                    if (int.TryParse(time.Substring(0, time.Length - 2), out int msValue))
                    {
                        return msValue.ToString();
                    }
                }
                else if (time.EndsWith("s"))
                {
                    if (double.TryParse(time.Substring(0, time.Length - 1), out double sValue))
                    {
                        return (sValue * 1000).ToString();
                    }
                }
            }

            // Default values based on strength
            return strength.ToLower() switch
            {
                "none" => "0",
                "x-weak" => "50",
                "weak" => "100",
                "medium" => "250",
                "strong" => "500",
                "x-strong" => "750",
                _ => "250" // Default is medium
            };
        }

        /// <summary>
        /// Transforms text according to say-as rules.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <param name="interpretAs">How to interpret the text</param>
        /// <param name="format">Optional format specifier</param>
        /// <returns>Text transformed for pronunciation</returns>
        private string TransformSayAs(string text, string? interpretAs, string? format)
        {
            // A say-as element without interpret-as falls through to the default case.
            switch ((interpretAs ?? "").ToLowerInvariant())
            {
                case "cardinal":
                case "number":
                    // Ensure numbers are processed as cardinal numbers
                    return text;

                case "ordinal":
                    // Convert to ordinal representation
                    if (int.TryParse(text, out int number))
                    {
                        string suffix = number switch
                        {
                            1 => "st",
                            2 => "nd",
                            3 => "rd",
                            _ when number % 10 == 1 && number % 100 != 11 => "st",
                            _ when number % 10 == 2 && number % 100 != 12 => "nd",
                            _ when number % 10 == 3 && number % 100 != 13 => "rd",
                            _ => "th"
                        };

                        return $"{number}{suffix}";
                    }
                    return text;

                case "characters":
                case "spell-out":
                    // Spell out each character with spaces between
                    return string.Join(" ", text.ToCharArray().Select(c => c.ToString()));

                case "date":
                    // Format dates based on specified format
                    if (DateTime.TryParse(text, out DateTime date))
                    {
                        if (format == "mdy")
                        {
                            return $"{date:MMMM d, yyyy}";
                        }
                        else if (format == "dmy")
                        {
                            return $"{date:d MMMM yyyy}";
                        }
                        else if (format == "ymd")
                        {
                            return $"{date:yyyy MMMM d}";
                        }
                        else
                        {
                            // Default format
                            return $"{date:MMMM d, yyyy}";
                        }
                    }
                    return text;

                case "time":
                    // Format time for better reading
                    if (TimeSpan.TryParse(text, out TimeSpan time))
                    {
                        return $"{time.Hours}:{time.Minutes:00}";
                    }
                    return text;

                default:
                    return text;
            }
        }
    }

    /// <summary>
    /// Types of speech parameters extracted from SSML.
    /// </summary>
    public enum ParameterType
    {
        Pause,
        Emphasis,
        Rate,
        Pitch,
        Volume,
        Language
    }

    /// <summary>
    /// Represents a speech parameter extracted from SSML processing.
    /// </summary>
    public class SpeechParameter
    {
        /// <summary>
        /// Type of the speech parameter
        /// </summary>
        public ParameterType Type { get; }

        /// <summary>
        /// Value of the speech parameter
        /// </summary>
        public string Value { get; }

        /// <summary>
        /// Start position in the plain text
        /// </summary>
        public int StartPosition { get; }

        /// <summary>
        /// End position in the plain text
        /// </summary>
        public int EndPosition { get; }

        /// <summary>
        /// Creates a speech parameter.
        /// </summary>
        /// <param name="type">Parameter type</param>
        /// <param name="value">Parameter value</param>
        /// <param name="startPosition">Start position in the text</param>
        /// <param name="endPosition">End position in the text</param>
        public SpeechParameter(ParameterType type, string value, int startPosition, int endPosition)
        {
            Type = type;
            Value = value;
            StartPosition = startPosition;
            EndPosition = endPosition;
        }
    }
}