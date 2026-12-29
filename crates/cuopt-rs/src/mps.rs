//! Safe MPS export using a temporary file and atomic destination replacement.

use crate::{Bounds, Result, error::invalid};
use std::{
    borrow::Cow,
    collections::HashSet,
    fmt::Write as _,
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_EXPORT: AtomicU64 = AtomicU64::new(0);

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Write to a temporary file beside the destination, repair the native writer's
/// output, then atomically replace the destination.
/// Failures before replacement leave the destination unchanged.
pub(crate) fn write(
    destination: &Path,
    linear_rows: usize,
    quadratic_rows: usize,
    semicontinuous: &[(String, Bounds)],
    export: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    if destination.file_name().is_none() {
        return Err(invalid("MPS destination must name a file"));
    }

    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = loop {
        let id = NEXT_EXPORT.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".cuopt-rs-{}-{id}.mps", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => break Temporary(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    export(&temporary.0)?;
    if quadratic_rows != 0 {
        let original = fs::read_to_string(&temporary.0)?;
        if let Cow::Owned(repaired) =
            repair_quadratic_names(&original, linear_rows, quadratic_rows)?
        {
            fs::write(&temporary.0, repaired)?;
        }
    }
    if !semicontinuous.is_empty() {
        let original = fs::read_to_string(&temporary.0)?;
        let repaired = repair_semicontinuous_bounds(&original, semicontinuous)?;
        fs::write(&temporary.0, repaired)?;
    }
    fs::rename(&temporary.0, destination)?;

    Ok(())
}

// TODO(NVIDIA/cuopt#2396): remove this function.
fn repair_quadratic_names(
    text: &str,
    linear_rows: usize,
    quadratic_rows: usize,
) -> Result<Cow<'_, str>> {
    let mut in_rows = false;
    let mut row_names = Vec::new();
    let mut unique = HashSet::new();
    for line in text.lines() {
        if line == "ROWS" {
            in_rows = true;
            continue;
        }
        if in_rows && !line.starts_with(char::is_whitespace) {
            break;
        }
        if !in_rows {
            continue;
        }
        let mut fields = line.split_whitespace();
        let kind = fields.next();
        let name = fields
            .next()
            .ok_or_else(|| invalid("native MPS export is missing a row name"))?;
        if fields.next().is_some() || !unique.insert(name) {
            return Err(invalid(
                "native MPS export contains invalid or duplicate row names",
            ));
        }
        if kind != Some("N") {
            row_names.push(name);
        }
    }
    if row_names.len() != linear_rows + quadratic_rows {
        return Err(invalid(
            "native MPS export row count does not match the problem",
        ));
    }
    let mut replacements = Vec::new();
    let mut count = 0;
    let mut offset = 0;

    for line in text.split_inclusive('\n') {
        if !line.starts_with(char::is_whitespace) {
            let mut fields = line.split_whitespace();
            if fields.next() == Some("QCMATRIX") {
                let name = row_names
                    .get(linear_rows + count)
                    .ok_or_else(|| invalid("native MPS export has too many quadratic sections"))?;
                match fields.next() {
                    None => replacements.push((offset..offset + line.len(), *name)),
                    Some(actual) if actual == *name && fields.next().is_none() => {}
                    _ => {
                        return Err(invalid(
                            "native MPS quadratic section does not match its row name",
                        ));
                    }
                }
                count += 1;
            }
        }
        offset += line.len();
    }

    if count != quadratic_rows {
        return Err(invalid("native MPS export is missing quadratic sections"));
    }
    if replacements.is_empty() {
        return Ok(Cow::Borrowed(text));
    }

    let mut repaired = String::with_capacity(text.len());
    let mut start = 0;
    for (range, name) in replacements {
        repaired.push_str(&text[start..range.start]);
        repaired.push_str("QCMATRIX   ");
        repaired.push_str(name);
        repaired.push('\n');
        start = range.end;
    }

    repaired.push_str(&text[start..]);
    Ok(Cow::Owned(repaired))
}

/// Replaces the bounds of the semi-continuous variables. `SC` is the type of the upper bound.
///
/// cuOpt 26.10 writes these variables as continuous variables, which cannot be 0 if the lower bound
/// is more than 0.
// TODO(NVIDIA/cuopt#2492): remove this function.
fn repair_semicontinuous_bounds(text: &str, variables: &[(String, Bounds)]) -> Result<String> {
    let names: HashSet<_> = variables.iter().map(|(name, _)| name.as_str()).collect();
    let mut repaired = String::with_capacity(text.len());
    let mut in_bounds = false;
    let mut found = false;
    for line in text.split_inclusive('\n') {
        if !line.starts_with(char::is_whitespace) {
            in_bounds = line.trim_end() == "BOUNDS";
            repaired.push_str(line);
            if in_bounds {
                found = true;
                for (name, bounds) in variables {
                    let _ = writeln!(repaired, " LO BOUND1    {name} {}", bounds.lower);
                    let _ = writeln!(repaired, " SC BOUND1    {name} {}", bounds.upper);
                }
            }
            continue;
        }
        // The fields are the type, the name of the bounds, the variable and the value.
        let variable = line.split_whitespace().nth(2);
        if !(in_bounds && variable.is_some_and(|name| names.contains(name))) {
            repaired.push_str(line);
        }
    }
    if !found {
        return Err(invalid("native MPS export has no bounds section"));
    }

    Ok(repaired)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semicontinuous_variables_have_the_bound_type_sc() {
        let text = "NAME p\nROWS\n N OBJ\n G R0\nCOLUMNS\n    C0 R0 1\n    C10 R0 1\nRHS\n    RHS1      R0 1\nBOUNDS\n LO BOUND1    C0 2\n UP BOUND1    C0 10\n FX BOUND1    C1 5\n UP BOUND1    C10 4\nENDATA\n";
        let variables = [
            ("C0".to_owned(), Bounds::new(2.0, 10.0)),
            ("C1".to_owned(), Bounds::new(5.0, 5.0)),
        ];
        let repaired = repair_semicontinuous_bounds(text, &variables).unwrap();
        let expected = text.replace(
            " LO BOUND1    C0 2\n UP BOUND1    C0 10\n FX BOUND1    C1 5\n",
            " LO BOUND1    C0 2\n SC BOUND1    C0 10\n LO BOUND1    C1 5\n SC BOUND1    C1 5\n",
        );
        assert_eq!(repaired, expected);
        assert_eq!(
            repair_semicontinuous_bounds(&repaired, &variables).unwrap(),
            expected
        );
        assert!(repair_semicontinuous_bounds("NAME p\nENDATA\n", &variables).is_err());
    }

    #[test]
    fn repairs_only_missing_names_and_rejects_ambiguous_exports() {
        let text = "NAME p\nROWS\n N OBJ\n L row\n L QC0\n G named\nCOLUMNS\n    x OBJ 1\nQCMATRIX   \n    x x 1\nQCMATRIX   named\n    y y -1\nENDATA\n";
        let text = &text.replace("    x x 1", "    QCMATRIX QCMATRIX 1");
        let repaired = repair_quadratic_names(text, 1, 2).unwrap();
        assert_eq!(repaired, text.replace("QCMATRIX   \n", "QCMATRIX   QC0\n"));
        assert!(matches!(
            repair_quadratic_names(&repaired, 1, 2).unwrap(),
            Cow::Borrowed(_)
        ));
        assert!(repair_quadratic_names(&text.replace("L row", "L QC0"), 1, 2).is_err());
        assert!(
            repair_quadratic_names(&text.replace("QCMATRIX   named", "QCMATRIX   other"), 1, 2)
                .is_err()
        );
        assert!(repair_quadratic_names(text, 0, 2).is_err());
        assert!(repair_quadratic_names(&text.replace("QCMATRIX   named\n", ""), 1, 2).is_err());
    }

    #[test]
    fn failed_exports_leave_existing_destination_unchanged_and_clean_up() {
        let directory = std::env::temp_dir().join(format!("cuopt-mps-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let destination = directory.join("model.mps");
        fs::write(&destination, "original").unwrap();
        assert!(
            write(&destination, 0, 1, &[], |path| {
                fs::write(path, "broken")?;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(fs::read_to_string(&destination).unwrap(), "original");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_dir_all(directory).unwrap();
    }
}
