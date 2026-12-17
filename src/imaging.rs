use anyhow::Result;
use image::DynamicImage;
use std::io::Cursor;

/// Decode an image and apply its EXIF orientation tag.
/// Phone photos are frequently stored rotated with an orientation flag.
pub fn load_oriented(bytes: &[u8]) -> Result<DynamicImage> {
    let mut img = image::load_from_memory(bytes)?;
    if let Ok(exif) = exif::Reader::new().read_from_container(&mut Cursor::new(bytes)) {
        if let Some(field) = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
            if let Some(v) = field.value.get_uint(0) {
                img = match v {
                    2 => img.fliph(),
                    3 => img.rotate180(),
                    4 => img.flipv(),
                    5 => img.rotate90().fliph(),
                    6 => img.rotate90(),
                    7 => img.rotate270().fliph(),
                    8 => img.rotate270(),
                    _ => img,
                };
            }
        }
    }
    Ok(img)
}
