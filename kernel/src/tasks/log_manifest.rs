use std::mem::size_of;

use super::{FileDescriptor, OperationFailure, Resource, ResourceExhausted, TaskLimits};

/// Immutable identity observations for one selected log history. Only the concrete snapshot
/// task can construct this provenance; scan tasks and their executors share the same owner.
#[derive(Debug)]
pub struct LogIdentityManifest {
    log_root: String,
    files: Vec<FileDescriptor>,
    version: u64,
    retained_bytes: usize,
    path_bytes: usize,
    has_checkpoints: bool,
}

impl LogIdentityManifest {
    /// Borrows selected log files in path order, including their discovery identities.
    pub fn files(&self) -> &[FileDescriptor] {
        &self.files
    }

    /// Returns the canonical log-directory URL prefix used for discovery.
    pub fn log_root(&self) -> &str {
        &self.log_root
    }

    pub(crate) fn path_bytes(&self) -> Option<usize> {
        Some(self.path_bytes)
    }

    /// Returns the selected snapshot version.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Returns the conservative backing charge retained by this immutable owner.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Source-derived peak for canonical LogSegment construction.
    /// Each ParsedLogPath owns FileMeta's URL, its 25-byte filename and four-byte
    /// extension. try_from additionally collects the one extension slice into a
    /// Vec. The selected parser branches have no host/IDNA or checkpoint owners.
    /// The latest-commit clone and log-root URL coexist with the full commit Vec.
    /// Checkpoint selection additionally admits the canonical selector's grouping owners.
    pub(crate) fn segment_owner_peak(
        &self,
        limits: &TaskLimits,
    ) -> Result<usize, OperationFailure> {
        use super::json_schema_shape::vector_peak;
        let compute = || -> Option<usize> {
            if self.has_checkpoints {
                return self.checkpoint_segment_owner_peak();
            }
            let mut peak = vector_peak::<crate::path::ParsedLogPath>(self.files.len())?
                .checked_add(vector_peak::<u8>(self.log_root.len())?)?
                .checked_add(size_of::<crate::log_segment::LogSegment>())?;
            let mut latest = 0;
            for file in &self.files {
                let path = vector_peak::<u8>(file.path.len())?
                    .checked_add(25 + "json".len())?
                    .checked_add(vector_peak::<&str>(1)?)?;
                peak = peak.checked_add(path)?;
                latest = file.path.len().checked_add(25 + "json".len())?;
            }
            peak.checked_add(latest)
        };
        let peak = compute().ok_or_else(|| exhausted(Resource::TaskStateBytes, limits))?;
        check(Resource::TaskStateBytes, peak, limits)?;
        check(Resource::MetadataAllocatedBytes, peak, limits)?;
        Ok(peak)
    }

    fn checkpoint_segment_owner_peak(&self) -> Option<usize> {
        use super::json_schema_shape::{hash_peak, vector_peak};
        use crate::path::{CheckpointInstance, ParsedLogPath};

        // Parsed input, pending parts, grouped parts and selected files can coexist.
        // Hash keys clone UUID filenames; parsing also temporarily owns the UUID.
        let containers = vector_peak::<ParsedLogPath>(self.files.len())?
            .checked_mul(4)?
            .checked_add(hash_peak::<(CheckpointInstance, Vec<ParsedLogPath>)>(
                self.files.len(),
            )?)?
            .checked_add(vector_peak::<u8>(self.log_root.len())?)?
            .checked_add(size_of::<crate::log_segment::LogSegment>())?;
        self.files.iter().try_fold(containers, |total, file| {
            let name = file.path.strip_prefix(&self.log_root)?;
            // Include the latest-commit clone and URL join relocation. Bounding extension
            // and UUID owners by filename length avoids a second checkpoint filename parser.
            total
                .checked_add(vector_peak::<u8>(file.path.len())?.checked_mul(2)?)?
                .checked_add(vector_peak::<u8>(name.len())?.checked_mul(4)?)?
                .checked_add(vector_peak::<&str>(
                    name.bytes().filter(|b| *b == b'.').count(),
                )?)
        })
    }

    /// Selects the canonical segment and retains only its discovered file identities.
    /// The caller also admits simultaneous task ownership against its ledger before this call.
    pub(crate) fn select_log_segment(
        &mut self,
        table_root: &url::Url,
        requested: Option<u64>,
        limits: &TaskLimits,
    ) -> Result<crate::log_segment::LogSegment, OperationFailure> {
        if table_root.cannot_be_a_base()
            || table_root.query().is_some()
            || table_root.fragment().is_some()
            || !table_root.path().ends_with('/')
            || self.log_root.strip_prefix(table_root.as_str()) != Some("_delta_log/")
            || requested.is_some_and(|version| version > i64::MAX as u64)
        {
            return Err(OperationFailure::malformed_response());
        }
        self.segment_owner_peak(limits)?;
        // The table URL is already parsed and the manifest admits only ASCII
        // immediate-child names with a twenty-digit version prefix. Relative joins
        // preserve that host without re-entering URL/IDNA parsing on each file.
        let log_root = table_root
            .join("_delta_log/")
            .map_err(|_| OperationFailure::malformed_response())?;
        if log_root.as_str() != self.log_root {
            return Err(OperationFailure::malformed_response());
        }
        let commits = self
            .files
            .iter()
            .map(|file| {
                let name = file
                    .path
                    .strip_prefix(&self.log_root)
                    .ok_or_else(OperationFailure::malformed_response)?;
                let location = log_root
                    .join(name)
                    .map_err(|_| OperationFailure::malformed_response())?;
                if location.as_str() != file.path {
                    return Err(OperationFailure::malformed_response());
                }
                let meta = crate::FileMeta {
                    location,
                    size: file.size,
                    last_modified: file.modification_time,
                };
                crate::path::ParsedLogPath::try_from(meta)
                    .map_err(|error| OperationFailure::new(super::FailureKind::Engine, error))?
                    .ok_or_else(OperationFailure::malformed_response)
            })
            .collect::<Result<Vec<_>, OperationFailure>>()?;
        if self.has_checkpoints {
            if commits
                .iter()
                .any(|file| !file.is_commit() && !file.is_checkpoint())
            {
                return Err(OperationFailure::malformed_response());
            }
            let listed = crate::log_segment_files::LogSegmentFiles::build_log_segment_files(
                commits
                    .into_iter()
                    .filter(|file| requested.is_none_or(|version| file.version <= version))
                    .map(Ok),
                Vec::new(),
                0,
                requested,
            )
            .map_err(|error| OperationFailure::new(super::FailureKind::Engine, error))?;
            let segment =
                crate::log_segment::LogSegment::try_new(listed, log_root, requested, None)
                    .map_err(|error| OperationFailure::new(super::FailureKind::Engine, error))?;
            if segment.checkpoint_version.is_none()
                && segment
                    .listed
                    .ascending_commit_files
                    .first()
                    .map(|file| file.version)
                    != Some(0)
            {
                return Err(OperationFailure::new(
                    super::FailureKind::Engine,
                    crate::Error::MissingVersion,
                ));
            }
            // Both selected lists are path ordered, like the admitted discovery page.
            let mut commits = segment.listed.ascending_commit_files.iter().peekable();
            let mut parts = segment.listed.checkpoint_parts.iter().peekable();
            let latest = segment.listed.latest_commit_file.as_ref();
            self.files.retain(|file| {
                let path = file.path.as_str();
                while commits
                    .peek()
                    .is_some_and(|entry| entry.location.location.as_str() < path)
                {
                    commits.next();
                }
                while parts
                    .peek()
                    .is_some_and(|entry| entry.location.location.as_str() < path)
                {
                    parts.next();
                }
                commits
                    .peek()
                    .is_some_and(|entry| entry.location.location.as_str() == path)
                    || parts
                        .peek()
                        .is_some_and(|entry| entry.location.location.as_str() == path)
                    || latest.is_some_and(|entry| entry.location.location.as_str() == path)
            });
            // A subset of the checked sum established by try_new cannot overflow.
            self.path_bytes = self.files.iter().map(|file| file.path.len()).sum();
            self.version = segment.end_version;
            return Ok(segment);
        }
        if requested.is_some_and(|version| version != self.version) {
            return Err(OperationFailure::new(
                super::FailureKind::Engine,
                crate::Error::MissingVersion,
            ));
        }
        let latest = commits.last().cloned();
        Ok(crate::log_segment::LogSegment {
            end_version: self.version,
            checkpoint_version: None,
            log_root,
            listed: crate::log_segment_files::LogSegmentFiles {
                ascending_commit_files: commits,
                latest_commit_file: latest,
                max_published_version: Some(self.version),
                ..Default::default()
            },
            last_checkpoint_metadata: None,
        })
    }

    // Takes already admitted ownership; performs no allocations. The task separately admits
    // its Arc allocation and charges simultaneous owners before calling this constructor.
    pub(crate) fn try_new(
        log_root: String,
        files: Vec<FileDescriptor>,
        limits: &TaskLimits,
    ) -> Result<Self, OperationFailure> {
        if files.is_empty() {
            return Err(OperationFailure::new(
                super::FailureKind::Engine,
                crate::Error::MissingVersion,
            ));
        }
        if !log_root.ends_with('/') {
            return Err(OperationFailure::malformed_response());
        }
        check(Resource::LogDescriptors, files.len(), limits)?;
        let base = files
            .capacity()
            .checked_mul(size_of::<FileDescriptor>())
            .and_then(|n| n.checked_add(log_root.capacity()))
            .and_then(|n| n.checked_add(size_of::<Self>() + 2 * size_of::<usize>()))
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, limits))?;
        let mut retained_bytes = base;
        let has_checkpoints = files
            .iter()
            .any(|file| commit_version(&log_root, &file.path).is_none());
        let mut path_bytes = 0usize;
        let mut version = 0;
        let mut previous = None;
        for (index, file) in files.iter().enumerate() {
            let name = file
                .path
                .strip_prefix(&log_root)
                .ok_or_else(OperationFailure::malformed_response)?;
            if name.len() < 25
                || name.as_bytes()[20] != b'.'
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
                || previous.is_some_and(|path: &str| path >= file.path.as_str())
            {
                return Err(OperationFailure::malformed_response());
            }
            version = name.as_bytes()[..20]
                .iter()
                .try_fold(0u64, |version, digit| {
                    if !digit.is_ascii_digit() {
                        return None;
                    }
                    version
                        .checked_mul(10)?
                        .checked_add(u64::from(digit - b'0'))
                })
                .ok_or_else(OperationFailure::malformed_response)?;
            if version > i64::MAX as u64 {
                return Err(OperationFailure::malformed_response());
            }
            if !has_checkpoints && version != index as u64 {
                return Err(OperationFailure::new(
                    super::FailureKind::Engine,
                    crate::Error::MissingVersion,
                ));
            }
            previous = Some(&file.path);
            path_bytes = path_bytes
                .checked_add(file.path.len())
                .ok_or_else(|| exhausted(Resource::TaskStateBytes, limits))?;
            retained_bytes = retained_bytes
                .checked_add(file.path.capacity())
                .ok_or_else(|| exhausted(Resource::TaskStateBytes, limits))?;
            check(Resource::TaskStateBytes, retained_bytes, limits)?;
        }
        Ok(Self {
            log_root,
            files,
            version,
            retained_bytes,
            path_bytes,
            has_checkpoints,
        })
    }
}

/// Parses only canonical, immediate-child, twenty-digit JSON commit names without allocating.
pub(crate) fn commit_version(root: &str, path: &str) -> Option<u64> {
    let name = path.strip_prefix(root)?;
    if name.len() != 25 || !name.ends_with(".json") {
        return None;
    }
    name.as_bytes()[..20]
        .iter()
        .try_fold(0u64, |version, digit| {
            if !digit.is_ascii_digit() {
                return None;
            }
            version
                .checked_mul(10)?
                .checked_add(u64::from(digit - b'0'))
        })
}

/// Parses the version prefix of a checkpoint candidate without allocating.
/// The canonical selector validates the complete checkpoint name after discovery.
pub(crate) fn checkpoint_version(root: &str, path: &str) -> Option<u64> {
    let name = path.strip_prefix(root)?;
    if !name.get(20..)?.starts_with(".checkpoint.") {
        return None;
    }
    name.get(..20)?.parse().ok()
}

fn check(resource: Resource, observed: usize, limits: &TaskLimits) -> Result<(), OperationFailure> {
    if observed > limits.limit(resource) {
        return Err(ResourceExhausted {
            resource,
            limit: limits.limit(resource),
            observed,
        }
        .into());
    }
    Ok(())
}

fn exhausted(resource: Resource, limits: &TaskLimits) -> OperationFailure {
    ResourceExhausted {
        resource,
        limit: limits.limit(resource),
        observed: usize::MAX,
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::super::{FailureKind, ObjectIdentity};
    use super::*;

    #[test]
    fn checkpoint_required_history_selects_checkpoint_and_tail() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("https://example.com/table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap().to_string();
        for checkpoint in [
            "00000000000000000005.checkpoint.parquet",
            "00000000000000000005.checkpoint.11111111-1111-1111-1111-111111111111.json",
            "00000000000000000005.checkpoint.11111111-1111-1111-1111-111111111111.parquet",
        ] {
            for version in 5..=7 {
                let mut names = vec![checkpoint.to_owned()];
                names.extend((6..=7).map(|v| format!("{v:020}.json")));
                let files = names
                    .iter()
                    .map(|name| FileDescriptor {
                        path: format!("{log_root}{name}"),
                        size: 1,
                        modification_time: 0,
                        identity: ObjectIdentity::new([1; 32]),
                    })
                    .collect();
                let mut manifest =
                    LogIdentityManifest::try_new(log_root.clone(), files, &limits).unwrap();
                let segment = manifest
                    .select_log_segment(&root, Some(version), &limits)
                    .unwrap();
                assert_eq!(manifest.version(), version);
                assert_eq!(segment.end_version, version);
                assert_eq!(segment.checkpoint_version, Some(5));
                assert_eq!(segment.listed.checkpoint_parts[0].filename, checkpoint);
                assert_eq!(
                    segment
                        .listed
                        .ascending_commit_files
                        .iter()
                        .map(|file| file.version)
                        .collect::<Vec<_>>(),
                    (6..=version).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn exact_checkpoint_selection_retains_same_version_commit_identity() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("https://example.com/table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap().to_string();
        let names = [
            "00000000000000000005.checkpoint.parquet",
            "00000000000000000005.json",
            "00000000000000000006.json",
            "00000000000000000007.json",
        ];
        let files = names
            .iter()
            .enumerate()
            .map(|(index, name)| FileDescriptor {
                path: format!("{log_root}{name}"),
                size: 1,
                modification_time: 0,
                identity: ObjectIdentity::new([index as u8; 32]),
            })
            .collect();
        let mut manifest = LogIdentityManifest::try_new(log_root, files, &limits).unwrap();
        let segment = manifest
            .select_log_segment(&root, Some(5), &limits)
            .unwrap();
        assert_eq!(segment.end_version, 5);
        assert_eq!(segment.checkpoint_version, Some(5));
        assert_eq!(manifest.files().len(), 2);
        assert!(manifest.files()[0].path.ends_with(names[0]));
        assert!(manifest.files()[1].path.ends_with(names[1]));
        assert_eq!(manifest.files()[1].identity, ObjectIdentity::new([1; 32]));
    }

    #[test]
    fn checkpoint_required_history_rejects_missing_base_or_tail() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("https://example.com/table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap().to_string();
        for names in [
            vec!["00000000000000000006.json", "00000000000000000007.json"],
            vec![
                "00000000000000000005.checkpoint.parquet",
                "00000000000000000007.json",
            ],
            vec![
                "00000000000000000005.checkpoint.0000000001.0000000002.parquet",
                "00000000000000000006.json",
            ],
        ] {
            let files = names
                .iter()
                .map(|name| FileDescriptor {
                    path: format!("{log_root}{name}"),
                    size: 1,
                    modification_time: 0,
                    identity: ObjectIdentity::new([1; 32]),
                })
                .collect();
            let result = LogIdentityManifest::try_new(log_root.clone(), files, &limits)
                .and_then(|mut manifest| manifest.select_log_segment(&root, None, &limits));
            assert!(result.is_err(), "incomplete history accepted: {names:?}");
        }
    }

    #[test]
    fn canonical_selection_discards_old_history_and_incomplete_newer_checkpoint() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("https://example.com/table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap().to_string();
        let names = [
            "00000000000000000000.json",
            "00000000000000000005.checkpoint.0000000001.0000000002.parquet",
            "00000000000000000005.checkpoint.0000000002.0000000002.parquet",
            "00000000000000000006.json",
            "00000000000000000008.checkpoint.0000000001.0000000002.parquet",
        ];
        let files = names
            .iter()
            .enumerate()
            .map(|(index, name)| FileDescriptor {
                path: format!("{log_root}{name}"),
                size: 1,
                modification_time: 0,
                identity: ObjectIdentity::new([index as u8; 32]),
            })
            .collect();
        let mut manifest = LogIdentityManifest::try_new(log_root, files, &limits).unwrap();
        let peak = manifest.segment_owner_peak(&limits).unwrap();
        let failure = manifest
            .select_log_segment(
                &root,
                None,
                &limits.with_limit(Resource::TaskStateBytes, peak - 1),
            )
            .unwrap_err();
        assert!(matches!(failure.kind(), FailureKind::ResourceExhausted(_)));
        assert_eq!(
            manifest.files().len(),
            names.len(),
            "refusal must not mutate discovery"
        );
        let segment = manifest.select_log_segment(&root, None, &limits).unwrap();
        assert_eq!(manifest.version(), 6);
        assert_eq!(segment.checkpoint_version, Some(5));
        assert_eq!(segment.listed.checkpoint_parts.len(), 2);
        assert_eq!(manifest.files().len(), 3);
        for (index, file) in manifest.files().iter().enumerate() {
            assert!(file.path.ends_with(names[index + 1]));
            assert_eq!(file.identity, ObjectIdentity::new([(index + 1) as u8; 32]));
        }
        assert_eq!(
            manifest.path_bytes(),
            Some(manifest.files().iter().map(|file| file.path.len()).sum())
        );
    }

    #[test]
    fn canonical_segment_admission_boundary_and_root_binding() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("https://xn--bcher-kva.example/t%20able/").unwrap();
        let log_root = root.join("_delta_log/").unwrap().to_string();
        let file = FileDescriptor {
            path: format!("{log_root}00000000000000000000.json"),
            size: 1,
            modification_time: 0,
            identity: ObjectIdentity::new([1; 32]),
        };
        let mut manifest = LogIdentityManifest::try_new(log_root, vec![file], &limits).unwrap();
        let peak = manifest.segment_owner_peak(&limits).unwrap();
        let segment = manifest
            .select_log_segment(
                &root,
                None,
                &limits.with_limit(Resource::TaskStateBytes, peak),
            )
            .unwrap();
        assert_eq!(
            segment.listed.ascending_commit_files[0]
                .location
                .location
                .as_str(),
            manifest.files()[0].path
        );
        let failure = manifest
            .select_log_segment(
                &root,
                None,
                &limits.with_limit(Resource::TaskStateBytes, peak - 1),
            )
            .unwrap_err();
        assert!(matches!(failure.kind(), FailureKind::ResourceExhausted(e)
            if e.resource == Resource::TaskStateBytes && e.observed == peak));
        let other = url::Url::parse("https://other.example/table/").unwrap();
        assert_eq!(
            manifest
                .select_log_segment(&other, None, &limits)
                .unwrap_err()
                .kind(),
            FailureKind::MalformedResponse
        );
    }
}
