//! Export and coordinate transformation pipeline.

pub mod bvh;
pub mod canonical;
pub mod coords;
pub mod fbx;

pub use canonical::*;
pub use coords::*;
pub use fbx::*;

use anyhow::{bail, Result};
use std::fs::File;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::skeleton::PoseFrame;

fn validate_frame_indices(indices: impl IntoIterator<Item = usize>) -> Result<()> {
    let mut previous = None;
    for index in indices {
        if let Some(p) = previous {
            if index <= p {
                bail!("Frame indices must be strictly increasing (got {index} after {p})");
            }
        }
        previous = Some(index);
    }
    Ok(())
}

fn animation_origin(frames: &[PoseFrame], fps: f64) -> Result<usize> {
    let Some(first) = frames.first() else {
        bail!("Cannot export an empty animation");
    };
    if !fps.is_finite() || fps <= 0.0 {
        bail!("Invalid animation FPS: {fps}");
    }
    validate_frame_indices(frames.iter().map(|f| f.frame_index))?;
    Ok(first.frame_index)
}

pub(crate) fn atomic_write_file(
    path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempPath<'a>(Option<&'a Path>);
    impl Drop for TempPath<'_> {
        fn drop(&mut self) {
            if let Some(path) = &self.0 {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    for _ in 0..128 {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let name = format!(".kinara-{}-{id}.tmp", std::process::id());
        if path
            .file_name()
            .is_some_and(|dest| dest.eq_ignore_ascii_case(&name))
        {
            continue;
        }
        let candidate = path.with_file_name(name);
        // Exclusive creation ensures that even stale temp files are never truncated or removed.
        let file = match File::create_new(&candidate) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let mut cleanup = TempPath(Some(&candidate));
        let mut writer = BufWriter::new(file);
        write_fn(&mut writer)?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&candidate, path)?;
        cleanup.0 = None;
        return Ok(());
    }
    bail!(
        "Could not create a temporary sibling for {}",
        path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    pub(super) struct TestDir(pub(super) PathBuf);

    impl TestDir {
        pub(super) fn new() -> Self {
            static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);
            let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir()
                .join(format!("kinara-export-{}-{stamp}-{id}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn atomic_writer_leaves_other_files_and_failed_destinations_untouched() {
        let dir = TestDir::new();
        let path = dir.0.join("clip.bvh");
        let sibling = path.with_extension("bvh.tmp");
        fs::write(&path, "original").unwrap();
        fs::write(&sibling, "unrelated").unwrap();

        let err = atomic_write_file(&path, |out| {
            out.write_all(b"incomplete")?;
            bail!("write aborted")
        });
        assert!(err.is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "original");
        assert_eq!(fs::read_to_string(&sibling).unwrap(), "unrelated");
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);

        atomic_write_file(&path, |out| Ok(out.write_all(b"complete")?)).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "complete");
        assert_eq!(fs::read_to_string(&sibling).unwrap(), "unrelated");
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);

        let directory_target = dir.0.join("cannot_replace");
        fs::create_dir(&directory_target).unwrap();
        assert!(atomic_write_file(&directory_target, |_| Ok(())).is_err());
        assert!(directory_target.is_dir());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 3);
    }
}
