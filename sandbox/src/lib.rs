//! Lotus sandboxes for Modal. Measured there with a probe:
//! containers run in gVisor as root; bubblewrap works; overlay, FUSE and
//! tmpfs mounts are blocked; cgroups accept limits but don't enforce them.
//! So: bwrap for isolation, rlimits plus a uid per sandbox for resources, and
//! copies (not overlays) for templates and forks.
//!
//! The jail, the pool and the daemon need Linux; the protocol and the client
//! build everywhere.

pub mod client;
pub mod proto;

#[cfg(unix)]
pub mod daemon;
#[cfg(unix)]
pub mod jail;
#[cfg(unix)]
pub mod pool;

pub use client::{Cluster, RemoteSandbox};
#[cfg(unix)]
pub use pool::{BwrapSandbox, Pool, Stats};
