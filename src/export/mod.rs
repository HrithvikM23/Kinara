//! Export and coordinate transformation pipeline.

pub mod bvh;
pub mod canonical;
pub mod coords;
pub mod fbx;

pub use canonical::*;
pub use coords::*;
pub use fbx::*;

use anyhow::Result;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) fn atomic_write_file(
    path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("out");
    let tmp = path.with_extension(format!("{ext}.tmp"));
    let res = (|| -> Result<()> {
        let mut writer = BufWriter::new(File::create(&tmp)?);
        write_fn(&mut writer)?;
        writer.flush()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}
