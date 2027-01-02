//! Why a kernel cannot be compiled.

use std::fmt;

/// The text of each kind is a message for the author of the kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The kernel needs more OCM, microcode, sync counts or address registers than the chip has.
    /// The same kernel with smaller tiles or fewer jobs can fit.
    TooLarge(String),
    /// The kernel is incorrect.
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// The same kind of error with a message made from this message.
    pub(super) fn map(self, change: impl FnOnce(String) -> String) -> Self {
        match self {
            Self::TooLarge(text) => Self::TooLarge(change(text)),
            Self::Invalid(text) => Self::Invalid(change(text)),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (Self::TooLarge(text) | Self::Invalid(text)) = self;
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(text: String) -> Self {
        Self::Invalid(text)
    }
}

impl From<&str> for Error {
    fn from(text: &str) -> Self {
        Self::Invalid(text.into())
    }
}

impl From<Error> for String {
    fn from(error: Error) -> Self {
        error.to_string()
    }
}
