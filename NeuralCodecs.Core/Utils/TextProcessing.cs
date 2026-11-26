using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace NeuralCodecs.Core.Utils
{
    /// <summary>
    /// Handles text preprocessing and normalization for optimized TTS results.
    /// </summary>
    public class TextProcessing
    {
        private static readonly Regex NumberPattern = new Regex(@"\b-?\d+(\.\d+)?\b", RegexOptions.Compiled);
        private static readonly Regex DatePattern = new Regex(@"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", RegexOptions.Compiled);
        private static readonly Regex TimePattern = new Regex(@"\b\d{1,2}:\d{2}(:\d{2})?(\s*(am|pm|AM|PM))?\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);
        private static readonly Regex AbbreviationPattern = new Regex(@"\b([A-Z]\.)+\b", RegexOptions.Compiled);
        private static readonly Regex UrlPattern = new Regex(@"(https?://|www\.)\S+\.\S+(/\S*)?", RegexOptions.Compiled);
        private static readonly Regex EmailPattern = new Regex(@"\b[\w._%+-]+@[\w.-]+\.[A-Za-z]{2,}\b", RegexOptions.Compiled);
        private static readonly Regex OrdinalNumberPattern = new Regex(@"\b(\d+)(st|nd|rd|th)\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);
        private static readonly Regex CurrencyPattern = new Regex(@"\$\s*(\d+(\.\d+)?)", RegexOptions.Compiled);
        private static readonly Regex PhoneNumberPattern = new Regex(@"\b(\+?\d{1,3}[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b", RegexOptions.Compiled);
        
        private static readonly Dictionary<string, string> CommonAbbreviations = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            { "Dr.", "Doctor" },
            { "Mr.", "Mister" },
            { "Mrs.", "Misses" },
            { "Ms.", "Miss" },
            { "Prof.", "Professor" },
            { "etc.", "etcetera" },
            { "i.e.", "that is" },
            { "e.g.", "for example" },
            { "vs.", "versus" },
            { "St.", "Saint" },
            { "Jr.", "Junior" },
            { "Sr.", "Senior" },
            { "Inc.", "Incorporated" },
            { "Ltd.", "Limited" },
            { "Corp.", "Corporation" },
            { "PhD.", "Doctor of Philosophy" },
            { "M.D.", "Medical Doctor" },
            { "B.A.", "Bachelor of Arts" },
            { "B.S.", "Bachelor of Science" },
            { "M.A.", "Master of Arts" },
            { "M.S.", "Master of Science" },
            { "No.", "Number" },
            { "Apt.", "Apartment" },
            { "Dept.", "Department" },
            { "Est.", "Established" },
            { "Gov.", "Governor" },
            { "Co.", "Company" }
        };

        private readonly Dictionary<string, string> PronunciationDictionary;
        private readonly bool UseSmartNumberFormatting;
        private readonly bool ExpandAbbreviations;
        private readonly bool ProcessUrls;
        private bool UseSsmlFormatting;
        private readonly IDictionary<string, string> _cache;
        private readonly int _maxCacheSize;

        /// <summary>
        /// Initializes a new instance of the TextProcessing class.
        /// </summary>
        /// <param name="useSmartNumberFormatting">Whether to apply smart number formatting</param>
        /// <param name="expandAbbreviations">Whether to expand common abbreviations</param>
        /// <param name="processUrls">Whether to process URLs and emails</param>
        /// <param name="useSsmlFormatting">Whether to format output with SSML tags</param>
        /// <param name="customPronunciationDictionary">Optional custom pronunciation dictionary</param>
        /// <param name="maxCacheSize">Maximum number of items to cache for performance</param>
        public TextProcessing(
            bool useSmartNumberFormatting = true,
            bool expandAbbreviations = true,
            bool processUrls = true,
            bool useSsmlFormatting = false,
            Dictionary<string, string>? customPronunciationDictionary = null,
            int maxCacheSize = 1000)
        {
            UseSmartNumberFormatting = useSmartNumberFormatting;
            ExpandAbbreviations = expandAbbreviations;
            ProcessUrls = processUrls;
            UseSsmlFormatting = useSsmlFormatting;
            PronunciationDictionary = customPronunciationDictionary ?? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            _maxCacheSize = Math.Max(0, maxCacheSize);
            _cache = new Dictionary<string, string>(StringComparer.Ordinal);
        }

        /// <summary>
        /// Adds a custom pronunciation for a word.
        /// </summary>
        /// <param name="word">The word to customize</param>
        /// <param name="pronunciation">The desired pronunciation</param>
        public void AddCustomPronunciation(string word, string pronunciation)
        {
            if (string.IsNullOrWhiteSpace(word) || string.IsNullOrWhiteSpace(pronunciation))
                return;

            PronunciationDictionary[word.Trim()] = pronunciation.Trim();
            ClearCache(); // Clear cache when dictionary changes
        }

        /// <summary>
        /// Removes a custom pronunciation.
        /// </summary>
        /// <param name="word">The word to remove from custom pronunciations</param>
        public void RemoveCustomPronunciation(string word)
        {
            if (string.IsNullOrWhiteSpace(word))
                return;

            if (PronunciationDictionary.ContainsKey(word.Trim()))
            {
                PronunciationDictionary.Remove(word.Trim());
                ClearCache(); // Clear cache when dictionary changes
            }
        }

        /// <summary>
        /// Clears the internal cache.
        /// </summary>
        public void ClearCache()
        {
            _cache.Clear();
        }

        /// <summary>
        /// Process text for optimal TTS output.
        /// </summary>
        /// <param name="text">The input text</param>
        /// <returns>Processed text</returns>
        public string Process(string text)
        {
            if (string.IsNullOrEmpty(text))
                return text;

            // Check cache first for performance
            if (_maxCacheSize > 0 && _cache.TryGetValue(text, out string? processedText))
            {
                return processedText;
            }

            string result = text;

            // Apply custom pronunciations
            foreach (var entry in PronunciationDictionary)
            {
                result = Regex.Replace(result, $"\\b{Regex.Escape(entry.Key)}\\b", entry.Value, RegexOptions.IgnoreCase);
            }

            if (ExpandAbbreviations)
            {
                // Expand common abbreviations
                foreach (var abbr in CommonAbbreviations)
                {
                    result = Regex.Replace(result, $"\\b{Regex.Escape(abbr.Key)}\\b", abbr.Value, RegexOptions.IgnoreCase);
                }

                // Expand acronyms with dots like U.S.A. -> USA
                result = AbbreviationPattern.Replace(result, match => match.Value.Replace(".", ""));
            }

            if (ProcessUrls)
            {
                // Handle URLs
                result = UrlPattern.Replace(result, match =>
                {
                    var url = match.Value;
                    
                    // Describe URLs rather than speaking them character by character
                    if (url.Contains("http"))
                    {
                        return UseSsmlFormatting ? 
                            $"<say-as interpret-as=\"verbatim\">website link</say-as>" : 
                            "website link";
                    }
                    else
                    {
                        return UseSsmlFormatting ? 
                            $"<say-as interpret-as=\"verbatim\">web address</say-as>" : 
                            "web address";
                    }
                });

                // Handle emails
                result = EmailPattern.Replace(result, match => 
                {
                    return UseSsmlFormatting ? 
                        $"<say-as interpret-as=\"verbatim\">email address</say-as>" : 
                        "email address";
                });

                // Handle phone numbers
                result = PhoneNumberPattern.Replace(result, match => 
                {
                    var phoneNumber = match.Value;
                    return UseSsmlFormatting ? 
                        $"<say-as interpret-as=\"telephone\">{phoneNumber}</say-as>" : 
                        FormatPhoneNumber(phoneNumber);
                });
            }

            if (UseSmartNumberFormatting)
            {
                // Convert dates
                result = DatePattern.Replace(result, match =>
                {
                    var parts = match.Value.Split(new[] { '/', '-' });
                    if (parts.Length == 3)
                    {
                        if (int.TryParse(parts[0], out int day) && 
                            int.TryParse(parts[1], out int month) && 
                            int.TryParse(parts[2], out int year))
                        {
                            var dateStr = $"{day} {GetMonthName(month)} {year}";
                            return UseSsmlFormatting ? 
                                $"<say-as interpret-as=\"date\" format=\"dmy\">{day}/{month}/{year}</say-as>" : 
                                dateStr;
                        }
                    }
                    return match.Value;
                });

                // Convert times
                result = TimePattern.Replace(result, match =>
                {
                    var parts = match.Value.Split(':');
                    var hour = parts[0];
                    var minutePart = parts[1];
                    
                    string minute, suffix = "";
                    if (minutePart.Contains(" "))
                    {
                        var minuteSplit = minutePart.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                        minute = minuteSplit[0];
                        suffix = minuteSplit.Length > 1 ? minuteSplit[1] : "";
                    }
                    else
                    {
                        minute = minutePart;
                    }

                    if (UseSsmlFormatting)
                    {
                        return $"<say-as interpret-as=\"time\" format=\"hms12\">{match.Value}</say-as>";
                    }
                    else
                    {
                        if (minute == "00")
                            return $"{hour} o'clock {suffix}".Trim();
                        else
                            return $"{hour} {minute} {suffix}".Trim();
                    }
                });

                // Handle currency
                result = CurrencyPattern.Replace(result, match =>
                {
                    if (decimal.TryParse(match.Groups[1].Value, out decimal amount))
                    {
                        return UseSsmlFormatting ? 
                            $"<say-as interpret-as=\"currency\">USD {amount}</say-as>" : 
                            $"{ConvertCurrencyToWords(amount)} dollars";
                    }
                    return match.Value;
                });
                
                // Handle ordinal numbers (1st, 2nd, 3rd, etc.)
                result = OrdinalNumberPattern.Replace(result, match =>
                {
                    if (int.TryParse(match.Groups[1].Value, out int number))
                    {
                        return UseSsmlFormatting ? 
                            $"<say-as interpret-as=\"ordinal\">{number}</say-as>" : 
                            ConvertToOrdinalWords(number);
                    }
                    return match.Value;
                });

                // Convert cardinal numbers
                result = NumberPattern.Replace(result, match =>
                {
                    // Skip if the match is part of a pattern already handled
                    if (IsPartOfAlreadyProcessedPattern(match.Value, text, match.Index))
                    {
                        return match.Value;
                    }
                    
                    if (decimal.TryParse(match.Value, out decimal number))
                    {
                        if (UseSsmlFormatting)
                        {
                            if (number % 1 == 0) // Integer
                            {
                                return $"<say-as interpret-as=\"cardinal\">{(int)number}</say-as>";
                            }
                            else // Decimal
                            {
                                return $"<say-as interpret-as=\"number\" format=\"decimal\">{number}</say-as>";
                            }
                        }
                        else
                        {
                            if (number < 0)
                                return $"negative {ConvertToWords(Math.Abs((int)number))}";
                            else if (number % 1 == 0) // Integer
                                return ConvertToWords((int)number);
                            else // Decimal
                                return ConvertDecimalToWords(number);
                        }
                    }
                    return match.Value;
                });
            }

            // Cache the result if caching is enabled
            if (_maxCacheSize > 0)
            {
                if (_cache.Count >= _maxCacheSize)
                {
                    // Remove random entry if cache is full
                    var keyToRemove = _cache.Keys.First();
                    _cache.Remove(keyToRemove);
                }
                
                _cache[text] = result;
            }
            
            return result;
        }

        /// <summary>
        /// Checks if a number is part of a pattern already processed (like a date, time, currency, etc.)
        /// </summary>
        private bool IsPartOfAlreadyProcessedPattern(string value, string originalText, int position)
        {
            // Check if the number is part of a date
            if (DatePattern.IsMatch(originalText.Substring(Math.Max(0, position - 5), 
                Math.Min(15, originalText.Length - Math.Max(0, position - 5)))))
            {
                return true;
            }
            
            // Check if the number is part of a time
            if (TimePattern.IsMatch(originalText.Substring(Math.Max(0, position - 3), 
                Math.Min(10, originalText.Length - Math.Max(0, position - 3)))))
            {
                return true;
            }
            
            // Check if the number is part of currency
            if (CurrencyPattern.IsMatch(originalText.Substring(Math.Max(0, position - 2), 
                Math.Min(value.Length + 3, originalText.Length - Math.Max(0, position - 2)))))
            {
                return true;
            }
            
            // Check if the number is an ordinal
            if (OrdinalNumberPattern.IsMatch(originalText.Substring(Math.Max(0, position), 
                Math.Min(value.Length + 3, originalText.Length - position))))
            {
                return true;
            }
            
            return false;
        }

        /// <summary>
        /// Format phone number for better speech synthesis
        /// </summary>
        private string FormatPhoneNumber(string phoneNumber)
        {
            // Strip non-digit characters
            var digits = new string(phoneNumber.Where(char.IsDigit).ToArray());
            
            // Format based on digit count
            if (digits.Length == 10)
            {
                return $"{digits.Substring(0, 3)} {digits.Substring(3, 3)} {digits.Substring(6)}";
            }
            else if (digits.Length == 11 && digits[0] == '1')
            {
                return $"1 {digits.Substring(1, 3)} {digits.Substring(4, 3)} {digits.Substring(7)}";
            }
            
            // Default: separate into pairs for better pronunciation
            return string.Join(" ", Enumerable.Range(0, digits.Length / 2)
                .Select(i => digits.Substring(i * 2, Math.Min(2, digits.Length - i * 2))));
        }

        /// <summary>
        /// Detect natural pauses in text for realistic breathing and phrasing.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <returns>Text with breathing markers inserted</returns>
        public string InsertBreathingMarkers(string text)
        {
            if (string.IsNullOrEmpty(text))
                return text;

            string result = text;

            if (UseSsmlFormatting)
            {
                // Use SSML break tags for breathing markers
                result = Regex.Replace(result, @"([.!?])\s+", "$1 <break time=\"500ms\"/> ");
                
                // For long sentences without punctuation, add breathing markers
                result = Regex.Replace(result, @"([^.!?]{60,}?)(\s+and|\s+but|\s+or|\s+because|\s+however|\s+therefore)", 
                    "$1 <break time=\"300ms\"/>$2");
                
                // Add commas for natural pause points
                result = Regex.Replace(result, @"(\w+)(\s+and|\s+but|\s+or|\s+nor|\s+yet|\s+so)(\s+)", 
                    "$1, <break time=\"200ms\"/>$2$3");
            }
            else
            {
                // Add traditional breathing markers
                result = Regex.Replace(result, @"([.!?])\s+", "$1 <breath> ");
                
                // For long sentences without punctuation, add breathing markers
                result = Regex.Replace(result, @"([^.!?]{60,}?)(\s+and|\s+but|\s+or|\s+because|\s+however|\s+therefore)", 
                    "$1 <breath>$2");
                
                // Add commas for natural pause points in long segments
                result = Regex.Replace(result, @"([^,]{40,})(\s+and|\s+but|\s+or|\s+nor|\s+yet|\s+so)(\s+)", 
                    "$1,$2$3");
            }
            
            return result;
        }

        /// <summary>
        /// Normalizes text for better speech synthesis.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <returns>Normalized text</returns>
        public string NormalizeText(string text)
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            // Apply all normalization rules
            return Process(text);
        }

        /// <summary>
        /// Adds natural pauses to text for more realistic speech.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <returns>Text with natural pause markers</returns>
        public string AddNaturalPauses(string text)
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            return InsertBreathingMarkers(text);
        }

        /// <summary>
        /// Expands dates into a format more suitable for speech synthesis.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <returns>Text with expanded dates</returns>
        public string ExpandDates(string text)
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            // Convert dates from numeric format to word format
            return DatePattern.Replace(text, match =>
            {
                var parts = match.Value.Split(new[] { '/', '-' });
                if (parts.Length == 3)
                {
                    if (int.TryParse(parts[0], out int day) && 
                        int.TryParse(parts[1], out int month) && 
                        int.TryParse(parts[2], out int year))
                    {
                        return UseSsmlFormatting ?
                            $"<say-as interpret-as=\"date\" format=\"dmy\">{day}/{month}/{year}</say-as>" :
                            $"{day} {GetMonthName(month)} {year}";
                    }
                }
                return match.Value;
            });
        }
        
        /// <summary>
        /// Converts text to SSML format for improved speech synthesis control.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <param name="voiceName">Optional voice name to use</param>
        /// <param name="rate">Optional speech rate (default: medium)</param>
        /// <param name="pitch">Optional pitch adjustment (default: medium)</param>
        /// <returns>Text wrapped in SSML markup</returns>
        public string ConvertToSsml(string text, string? voiceName = null, string rate = "medium", string pitch = "medium")
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;
                
            // Process the text with SSML formatting enabled
            bool previousSsmlSetting = UseSsmlFormatting;
            try
            {
                // Force SSML formatting temporarily if needed
                UseSsmlFormatting = true;
                
                string processedText = Process(text);
                StringBuilder ssml = new StringBuilder();
                
                ssml.AppendLine("<speak version=\"1.0\" xmlns=\"http://www.w3.org/2001/10/synthesis\" xml:lang=\"en-US\">");
                
                if (!string.IsNullOrEmpty(voiceName))
                {
                    ssml.AppendLine($"<voice name=\"{voiceName}\">");
                }
                
                ssml.AppendLine($"<prosody rate=\"{rate}\" pitch=\"{pitch}\">");
                ssml.AppendLine(processedText);
                ssml.AppendLine("</prosody>");
                
                if (!string.IsNullOrEmpty(voiceName))
                {
                    ssml.AppendLine("</voice>");
                }
                
                ssml.AppendLine("</speak>");
                
                return ssml.ToString();
            }
            finally
            {
                // Restore previous setting
                UseSsmlFormatting = previousSsmlSetting;
            }
        }

        /// <summary>
        /// Applies emotion to text using SSML markup.
        /// </summary>
        /// <param name="text">Input text</param>
        /// <param name="emotion">Emotion to apply (happy, sad, angry, excited)</param>
        /// <returns>Text with emotion markup</returns>
        public string ApplyEmotion(string text, string emotion)
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            // Define emotion parameters
            string rate = "medium";
            string pitch = "medium";
            string volume = "medium";
            
            switch (emotion.ToLowerInvariant())
            {
                case "happy":
                    rate = "medium";
                    pitch = "high";
                    volume = "loud";
                    break;
                case "sad":
                    rate = "slow";
                    pitch = "low";
                    volume = "soft";
                    break;
                case "angry":
                    rate = "fast";
                    pitch = "low";
                    volume = "loud";
                    break;
                case "excited":
                    rate = "fast";
                    pitch = "high";
                    volume = "loud";
                    break;
            }
            
            if (UseSsmlFormatting)
            {
                return $"<prosody rate=\"{rate}\" pitch=\"{pitch}\" volume=\"{volume}\">{text}</prosody>";
            }
            
            // If SSML is not enabled, just return the text
            return text;
        }

        private string GetMonthName(int month)
        {
            return month switch
            {
                1 => "January",
                2 => "February",
                3 => "March",
                4 => "April",
                5 => "May",
                6 => "June",
                7 => "July",
                8 => "August",
                9 => "September",
                10 => "October",
                11 => "November",
                12 => "December",
                _ => month.ToString()
            };
        }

        private string ConvertToOrdinalWords(int number)
        {
            string word = ConvertToWords(number);
            
            if (number % 100 >= 11 && number % 100 <= 13)
            {
                return word + "th";
            }
            
            switch (number % 10)
            {
                case 1: return word + "st";
                case 2: return word + "nd";
                case 3: return word + "rd";
                default: return word + "th";
            }
        }
        
        private string ConvertCurrencyToWords(decimal amount)
        {
            int dollars = (int)Math.Floor(amount);
            int cents = (int)Math.Round((amount - dollars) * 100);
            
            string result = ConvertToWords(dollars);
            
            if (cents > 0)
            {
                result += $" and {cents} cent" + (cents != 1 ? "s" : "");
            }
            
            return result;
        }
        
        private string ConvertDecimalToWords(decimal number)
        {
            int integerPart = (int)Math.Floor(number);
            int decimalPart = (int)Math.Round((number - integerPart) * 100);
            
            string result = ConvertToWords(integerPart);
            
            if (decimalPart > 0)
            {
                result += $" point";
                foreach (char digit in decimalPart.ToString())
                {
                    result += $" {DigitToWord(digit - '0')}";
                }
            }
            
            return result;
        }
        
        private string DigitToWord(int digit)
        {
            return digit switch
            {
                0 => "zero",
                1 => "one",
                2 => "two",
                3 => "three",
                4 => "four",
                5 => "five",
                6 => "six",
                7 => "seven",
                8 => "eight",
                9 => "nine",
                _ => digit.ToString()
            };
        }

        private string ConvertToWords(int number)
        {
            if (number == 0)
                return "zero";

            if (number < 0)
                return $"negative {ConvertToWords(Math.Abs(number))}";

            if (number < 20)
            {
                return number switch
                {
                    1 => "one",
                    2 => "two",
                    3 => "three",
                    4 => "four",
                    5 => "five",
                    6 => "six",
                    7 => "seven",
                    8 => "eight",
                    9 => "nine",
                    10 => "ten",
                    11 => "eleven",
                    12 => "twelve",
                    13 => "thirteen",
                    14 => "fourteen",
                    15 => "fifteen",
                    16 => "sixteen",
                    17 => "seventeen",
                    18 => "eighteen",
                    19 => "nineteen",
                    _ => string.Empty
                };
            }

            if (number < 100)
            {
                var tens = number / 10;
                var remainder = number % 10;
                var tensWord = tens switch
                {
                    2 => "twenty",
                    3 => "thirty",
                    4 => "forty",
                    5 => "fifty",
                    6 => "sixty",
                    7 => "seventy",
                    8 => "eighty",
                    9 => "ninety",
                    _ => string.Empty
                };

                if (remainder > 0)
                    return $"{tensWord}-{ConvertToWords(remainder)}";
                else
                    return tensWord;
            }

            if (number < 1000)
            {
                var hundreds = number / 100;
                var remainder = number % 100;
                if (remainder > 0)
                    return $"{ConvertToWords(hundreds)} hundred and {ConvertToWords(remainder)}";
                else
                    return $"{ConvertToWords(hundreds)} hundred";
            }

            if (number < 1000000)
            {
                var thousands = number / 1000;
                var remainder = number % 1000;
                if (remainder > 0)
                {
                    if (remainder < 100)
                        return $"{ConvertToWords(thousands)} thousand and {ConvertToWords(remainder)}";
                    else
                        return $"{ConvertToWords(thousands)} thousand {ConvertToWords(remainder)}";
                }
                else
                    return $"{ConvertToWords(thousands)} thousand";
            }

            if (number < 1000000000)
            {
                var millions = number / 1000000;
                var remainder = number % 1000000;
                if (remainder > 0)
                {
                    if (remainder < 1000)
                        return $"{ConvertToWords(millions)} million and {ConvertToWords(remainder)}";
                    else
                        return $"{ConvertToWords(millions)} million {ConvertToWords(remainder)}";
                }
                else
                    return $"{ConvertToWords(millions)} million";
            }

            // Handle billions
            var billions = number / 1000000000;
            var remainderMillions = number % 1000000000;
            if (remainderMillions > 0)
            {
                if (remainderMillions < 1000000)
                    return $"{ConvertToWords(billions)} billion and {ConvertToWords(remainderMillions)}";
                else
                    return $"{ConvertToWords(billions)} billion {ConvertToWords(remainderMillions)}";
            }
            else
                return $"{ConvertToWords(billions)} billion";
        }
    }
}