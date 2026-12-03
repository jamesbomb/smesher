use anyhow::{Result, bail};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Default)]
pub struct Task {
    pub cancelled: Arc<AtomicBool>,
    pub progress: Arc<Mutex<Progress>>,
}

#[derive(Clone, Default)]
pub struct Progress {
    pub stage: String,
    pub fraction: f32,
}

impl Task {
    pub fn check(&self) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            bail!("Cancelled");
        }
        Ok(())
    }
    pub fn set(&self, stage: impl Into<String>, fraction: f32) -> Result<()> {
        self.check()?;
        *self.progress.lock().unwrap() = Progress {
            stage: stage.into(),
            fraction: fraction.clamp(0.0, 1.0),
        };
        Ok(())
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}
