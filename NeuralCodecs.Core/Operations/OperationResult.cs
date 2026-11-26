namespace NeuralCodecs.Core.Operations
{
    /// <summary>
    /// Represents the result of an operation, containing success status, result data, and error information.
    /// </summary>
    /// <typeparam name="T">The type of the result data.</typeparam>
    public record OperationResult<T>
    {
        /// <summary>
        /// Gets whether the operation was successful.
        /// </summary>
        public bool IsSuccess { get; init; }

        /// <summary>
        /// Gets the result data of the operation.
        /// </summary>
        public T? Value { get; init; }

        /// <summary>
        /// Gets any error that occurred during the operation.
        /// </summary>
        public Exception? Error { get; init; }

        /// <summary>
        /// Gets a message describing the operation outcome.
        /// </summary>
        public string Message { get; init; } = "";

        /// <summary>
        /// Creates a successful operation result with the specified data.
        /// </summary>
        public static OperationResult<T> Success(T result) =>
            new() { IsSuccess = true, Value = result };

        /// <summary>
        /// Creates a failed operation result with the specified message.
        /// </summary>
        public static OperationResult<T> Failure(string message) =>
            new() { IsSuccess = false, Message = message };

        /// <summary>
        /// Creates a failed operation result with the specified exception.
        /// </summary>
        public static OperationResult<T> Failure(Exception ex) =>
            new() { IsSuccess = false, Error = ex, Message = $"{ex.Message} {ex.InnerException?.Message}" };

        [Obsolete("Use Success() instead.")]
        public static OperationResult<T> FromSuccess(T result) =>
            new() { IsSuccess = true, Value = result };

        [Obsolete("Use Failure() instead.")]
        public static OperationResult<T> FromError(Exception ex) =>
            new() { IsSuccess = false, Error = ex, Message = $"{ex.Message} {ex.InnerException?.Message}" };

    }

    public record OperationResult : OperationResult<string>
    {
        /// <summary>
        /// Creates a successful operation result without any data.
        /// </summary>
        public static OperationResult Success() =>
            new() { IsSuccess = true, Value = "" };

        /// <summary>
        /// Creates a failed operation result with the specified message.
        /// </summary>
        public static new OperationResult Failure(string message) =>
            new() { IsSuccess = false, Message = message };
        /// <summary>
        /// Creates a failed operation result with the specified exception.
        /// </summary>
        public static new OperationResult Failure(Exception ex) =>
            new() { IsSuccess = false, Error = ex, Message = $"{ex.Message} {ex.InnerException?.Message}" };
    }
}