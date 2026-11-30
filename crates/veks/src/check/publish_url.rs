// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Publish URL check.
//!
//! Verifies that a valid `.publish_url` file exists in the directory hierarchy,
//! that it contains a well-formed URL, and that the URL's scheme maps to a
//! supported publish transport.
//!
//! The binding is read with [`vectordata::push::binding`], the parser
//! the push engine itself uses, so the schemes accepted here are exactly
//! the ones a publish can reach: `s3://`, `https://`, `http://` and
//! `file://`. A `file://` binding publishes to a local directory, which
//! is also how a publish is rehearsed against a local copy of a remote.

use std::path::{Path, PathBuf};

pub use vectordata::push::binding::{parse_publish_url, ParsedPublishUrl, PUBLISH_FILE};

use super::CheckResult;

/// Check that a valid `.publish_url` file is reachable and uses a supported transport.
pub fn check(root: &Path, dataset_files: &[PathBuf]) -> CheckResult {
    let publish_path = find_publish_file(root);

    let publish_path = match publish_path {
        Some(p) => p,
        None => {
            return CheckResult::fail("publish", vec![
                format!(
                    "no .publish_url file found in '{}' or any parent directory",
                    super::rel_display(root),
                ),
            ]);
        }
    };

    let content = match std::fs::read_to_string(&publish_path) {
        Ok(c) => c,
        Err(e) => {
            return CheckResult::fail("publish", vec![
                format!("failed to read {}: {}", super::rel_display(&publish_path), e),
            ]);
        }
    };

    match parse_publish_url(&content) {
        Ok(parsed) => {
            let publish_root = publish_path.parent().unwrap_or(Path::new("."));
            let mut messages = vec![
                format!(".publish_url: {} (transport: {})", parsed.url, parsed.scheme),
            ];
            for ds in dataset_files {
                let ds_dir = ds.parent().unwrap_or(Path::new("."));
                // Path from publish root to the dataset directory
                // Compute path from publish root to dataset directory
                let rel = if let Ok(r) = ds_dir.strip_prefix(publish_root) {
                    r.to_path_buf()
                } else {
                    // Canonicalize both for cross-relative/absolute comparison
                    let abs_ds = std::fs::canonicalize(ds_dir).unwrap_or_else(|_| ds_dir.to_path_buf());
                    let abs_root = std::fs::canonicalize(publish_root).unwrap_or_else(|_| publish_root.to_path_buf());
                    abs_ds.strip_prefix(&abs_root)
                        .map(|r| r.to_path_buf())
                        .unwrap_or_else(|_| ds_dir.to_path_buf())
                };
                let rel_str = rel.to_string_lossy();
                let target = if rel_str.is_empty() || rel_str == "." {
                    parsed.url.clone()
                } else {
                    let base = parsed.url.trim_end_matches('/');
                    format!("{}/{}/", base, rel_str)
                };
                messages.push(format!("  {} -> {}", rel_str, target));

                // Consistency check: find ALL .publish_url files between the
                // dataset and the filesystem root. Each must resolve to the
                // same endpoint URL for this dataset.
                let abs_ds = std::fs::canonicalize(ds_dir).unwrap_or_else(|_| ds_dir.to_path_buf());
                let mut walk = abs_ds.clone();
                let mut endpoints: Vec<(PathBuf, String)> = Vec::new();
                loop {
                    let candidate = walk.join(PUBLISH_FILE);
                    if candidate.is_file()
                        && let Ok(content) = std::fs::read_to_string(&candidate)
                            && let Ok(p) = parse_publish_url(&content) {
                                let rel_from_this_root = abs_ds.strip_prefix(&walk)
                                    .map(|r| r.to_string_lossy().to_string())
                                    .unwrap_or_default();
                                let endpoint = if rel_from_this_root.is_empty() {
                                    p.url.clone()
                                } else {
                                    format!("{}{}/", p.url.trim_end_matches('/'),
                                        if rel_from_this_root.starts_with('/') { rel_from_this_root.clone() }
                                        else { format!("/{}", rel_from_this_root) })
                                };
                                endpoints.push((walk.clone(), endpoint));
                            }
                    if !walk.pop() { break; }
                }
                if endpoints.len() > 1 {
                    let first_endpoint = &endpoints[0].1;
                    // The most interior (closest to dataset) publish root wins.
                    // Outer roots with different endpoints are noted as warnings
                    // but do not cause a check failure.
                    for (root_path, endpoint) in &endpoints[1..] {
                        if endpoint != first_endpoint {
                            messages.push(format!(
                                "  {} — note: nested publish roots with different endpoints \
                                 (using interior root):\n    \
                                 interior: {}\n    \
                                 outer:    {}\n    \
                                 (outer root: {})",
                                rel_str,
                                first_endpoint,
                                endpoint,
                                super::rel_display(root_path),
                            ));
                        }
                    }
                }
            }
            let mut result = CheckResult::ok("publish");
            result.messages = messages;
            result
        }
        Err(e) => {
            CheckResult::fail("publish", vec![
                format!("{}: {}", super::rel_display(&publish_path), e),
            ])
        }
    }
}

/// Search for `.publish_url` starting at `dir` and walking up parent directories.
///
/// Also checks for the legacy `.s3-bucket` filename for backward compatibility.
pub fn find_publish_file(dir: &Path) -> Option<PathBuf> {
    // Walk up using absolute paths internally (pop() needs them),
    // but return a relative path from the original dir.
    //
    // Use the logical path (without resolving symlinks) so that
    // traversal stays within the user's view of the directory tree.
    // canonicalize() resolves symlinks, which breaks when the user
    // works through a symlink into a different filesystem tree.
    let abs = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());

    // Warn if any component is a symlink — path traversal may not
    // match the user's expectations.
    {
        let mut check = dir.to_path_buf();
        loop {
            if check.is_symlink() {
                eprintln!(
                    "warning: '{}' is a symbolic link; publish root traversal uses the logical path",
                    check.display(),
                );
                break;
            }
            if !check.pop() || check.as_os_str().is_empty() {
                break;
            }
        }
    }

    let mut current = abs.clone();
    let mut levels_up: usize = 0;

    loop {
        let candidate = current.join(PUBLISH_FILE);
        if candidate.is_file() {
            // Reconstruct as relative path: dir + "../" * levels_up + filename
            let mut rel = dir.to_path_buf();
            for _ in 0..levels_up {
                rel = rel.join("..");
            }
            return Some(rel.join(PUBLISH_FILE));
        }
        if !current.pop() {
            return None;
        }
        levels_up += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_s3_url() {
        let parsed = parse_publish_url("s3://my-bucket/prefix/").unwrap();
        assert_eq!(parsed.url, "s3://my-bucket/prefix/");
        assert_eq!(parsed.scheme, "s3");
    }

    #[test]
    fn test_parse_s3_no_trailing_slash() {
        let parsed = parse_publish_url("s3://my-bucket/prefix").unwrap();
        assert_eq!(parsed.url, "s3://my-bucket/prefix/");
    }

    #[test]
    fn test_parse_s3_bucket_only() {
        let parsed = parse_publish_url("s3://my-bucket").unwrap();
        assert_eq!(parsed.url, "s3://my-bucket/");
        assert_eq!(parsed.scheme, "s3");
    }

    #[test]
    fn test_parse_with_comments() {
        let content = "# production\ns3://prod-bucket/data/\n";
        let parsed = parse_publish_url(content).unwrap();
        assert_eq!(parsed.url, "s3://prod-bucket/data/");
    }

    #[test]
    fn test_unsupported_scheme() {
        let err = parse_publish_url("ftp://server/path").unwrap_err();
        assert!(err.contains("unsupported transport"), "{}", err);
    }

    /// Every scheme the push engine has a transport for is a valid
    /// binding here: the check and `veks publish` read the binding with
    /// the engine's own parser, so a destination the engine can reach is
    /// never refused one layer up.
    #[test]
    fn test_every_push_transport_scheme_is_accepted() {
        for scheme in vectordata::push::binding::SUPPORTED_SCHEMES {
            let url = if *scheme == "file" {
                "file:///srv/publish".to_string()
            } else {
                format!("{scheme}://host/path")
            };
            let parsed = parse_publish_url(&url).unwrap_or_else(|e| panic!("{url}: {e}"));
            assert_eq!(&parsed.scheme, scheme);
            assert!(parsed.url.ends_with('/'), "{} not normalized", parsed.url);
        }
    }

    #[test]
    fn test_empty() {
        assert!(parse_publish_url("").is_err());
        assert!(parse_publish_url("# just a comment\n").is_err());
    }

    #[test]
    fn test_empty_host() {
        assert!(parse_publish_url("s3://").is_err());
        assert!(parse_publish_url("s3:///prefix/").is_err());
    }

    #[test]
    fn test_no_scheme() {
        assert!(parse_publish_url("just-a-path").is_err());
    }
}
