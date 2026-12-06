//! This module re-exports the different versions of arrow, parquet, and object_store we support.

#[cfg(feature = "arrow-60")]
mod arrow_compat_shims {
    pub use arrow_60 as arrow;
    pub use parquet_60 as parquet;

    pub mod object_store {
        pub use object_store_14::*;

        #[doc(hidden)]
        pub mod delta_kernel_compat {
            use std::ops::Range;

            use super::{Attributes, GetResult, GetResultPayload, ObjectMeta, PutResult};

            /// Creates a put result without an entity tag or object version.
            pub fn empty_put_result() -> PutResult {
                PutResult {
                    e_tag: None,
                    version: None,
                    extensions: Default::default(),
                }
            }

            /// Creates a get result from its payload, metadata, range, and attributes.
            pub fn get_result(
                payload: GetResultPayload,
                meta: ObjectMeta,
                range: Range<u64>,
                attributes: Attributes,
            ) -> GetResult {
                GetResult {
                    payload,
                    meta,
                    range,
                    attributes,
                    extensions: Default::default(),
                }
            }
        }
    }
}

#[cfg(all(
    feature = "arrow-59",
    not(feature = "arrow-60"),
    not(feature = "arrow-only")
))]
mod arrow_compat_shims {
    pub use arrow_59 as arrow;
    pub use parquet_59 as parquet;

    pub mod object_store {
        pub use object_store_13::*;

        #[doc(hidden)]
        pub mod delta_kernel_compat {
            use std::ops::Range;

            use super::{Attributes, GetResult, GetResultPayload, ObjectMeta, PutResult};

            /// Creates a put result without an entity tag or object version.
            pub fn empty_put_result() -> PutResult {
                PutResult {
                    e_tag: None,
                    version: None,
                }
            }

            /// Creates a get result from its payload, metadata, range, and attributes.
            pub fn get_result(
                payload: GetResultPayload,
                meta: ObjectMeta,
                range: Range<u64>,
                attributes: Attributes,
            ) -> GetResult {
                GetResult {
                    payload,
                    meta,
                    range,
                    attributes,
                }
            }
        }
    }
}

// AXON(arrow-only): Arrow 60 without object_store, Parquet I/O or the default engine. Parquet is
// present (with only its `arrow` feature) when `parquet-read-plan` is enabled.
#[cfg(all(feature = "arrow-only", not(feature = "arrow-60")))]
mod arrow_compat_shims {
    pub use arrow_60 as arrow;
    #[cfg(feature = "parquet-read-plan")]
    pub use parquet_60 as parquet;
}

// if nothing is enabled but we need arrow because of some other feature flag, throw compile-time
// error
#[cfg(all(
    feature = "need-arrow",
    not(feature = "arrow-59"),
    not(feature = "arrow-60"),
    not(feature = "arrow-only")
))]
compile_error!(
    "Requested a feature that needs arrow without enabling arrow. Please enable the `arrow-59`, `arrow-60` or `arrow-only` feature"
);

// `arrow-only` selects Arrow 60, while `arrow-59` selects Parquet and object_store built against
// Arrow 59. Their types would not line up.
#[cfg(all(
    feature = "arrow-only",
    feature = "arrow-59",
    not(feature = "arrow-60")
))]
compile_error!(
    "`arrow-only` (and `parquet-read-plan`) select Arrow 60 and cannot be combined with `arrow-59` alone. Enable `arrow-60` too, or drop `arrow-59`"
);

// The shared default-engine modules read and write Parquet through object_store.
#[cfg(all(
    feature = "default-engine-base",
    not(feature = "arrow-59"),
    not(feature = "arrow-60")
))]
compile_error!(
    "`default-engine-base` needs Parquet and object_store. Please enable the `arrow-59` or `arrow-60` feature"
);

#[cfg(any(feature = "arrow-59", feature = "arrow-60", feature = "arrow-only"))]
#[doc(hidden)]
pub use arrow_compat_shims::*;
