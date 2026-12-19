use anyhow::Error;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct Fault {
    code: &'static str,
    message: String,
}

pub fn fault(code: &'static str, message: impl Into<String>) -> Error {
    Fault {
        code,
        message: message.into(),
    }
    .into()
}

pub fn code(error: &Error) -> &'static str {
    error
        .downcast_ref::<Fault>()
        .map_or("IO_OR_DATA_ERROR", |e| e.code)
}
