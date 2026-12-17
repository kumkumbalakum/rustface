use crate::config::Config;
use crate::db::{self, App, Db};
use crate::engine::ops::cosine;
use crate::engine::pipeline::{sort_by_size, Pipeline};
use crate::engine::{Detection, FaceEngine, RgbImage};
use axum::extract::multipart::Multipart;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Semaphore;
use uuid::Uuid;

pub struct AppState {
    pub db: Db,
    pub engine: Arc<Pipeline>,
    pub cfg: Config,
    pub sem: Arc<Semaphore>,
    pub started: std::time::Instant,
}

pub type Shared = Arc<AppState>;

// ---------------------------------------------------------------- errors

pub struct ApiError {
    pub status: StatusCode,
    pub code: u32,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, code: status.as_u16() as u32, message: message.into() }
    }
    pub fn bad(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, msg)
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, msg)
    }
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, msg)
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, msg)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"code": self.code, "message": self.message}))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        tracing::error!("internal error: {e:#}");
        ApiError::internal(format!("{e}"))
    }
}

impl From<sqlx::Error> for ApiError {
    fn from(e: sqlx::Error) -> Self {
        tracing::error!("database error: {e}");
        ApiError::internal("database error")
    }
}

impl From<uuid::Error> for ApiError {
    fn from(_: uuid::Error) -> Self {
        ApiError::bad("invalid uuid")
    }
}

type ApiResult<T> = Result<T, ApiError>;

// ---------------------------------------------------------------- auth

#[derive(Clone)]
pub struct AuthApp(pub App);

impl axum::extract::FromRequestParts<Shared> for AuthApp {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        state: &Shared,
    ) -> Result<Self, Self::Rejection> {
        let key = parts
            .headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
            .or_else(|| query_of(&parts.uri, "api_key"))
            .ok_or_else(|| ApiError::unauthorized("missing x-api-key header"))?;
        let app = state
            .db
            .app_by_key(&key)
            .await?
            .ok_or_else(|| ApiError::unauthorized("invalid api key"))?;
        Ok(AuthApp(app))
    }
}

pub struct AdminAuth;

impl axum::extract::FromRequestParts<Shared> for AdminAuth {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        state: &Shared,
    ) -> Result<Self, Self::Rejection> {
        let token = parts
            .headers
            .get("x-admin-token")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
            .or_else(|| query_of(&parts.uri, "token"))
            .ok_or_else(|| ApiError::unauthorized("missing admin token"))?;
        if token != state.cfg.admin_token {
            return Err(ApiError::unauthorized("invalid admin token"));
        }
        Ok(AdminAuth)
    }
}

/// `det_prob_threshold` query parameter, as used by the CompreFace API.
fn det_thr(q: &HashMap<String, String>) -> f32 {
    q.get("det_prob_threshold")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 1.0)
}

fn query_of(uri: &Uri, key: &str) -> Option<String> {
    let q = uri.query()?;
    for pair in q.split('&') {
        let mut it = pair.splitn(2, '=');
        let k = it.next().unwrap_or("");
        if k == key {
            let v = it.next().unwrap_or("");
            return Some(urldecode(v));
        }
    }
    None
}

fn urldecode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

// ---------------------------------------------------------------- inference

pub struct FaceOut {
    pub det: Detection,
    pub embedding: Vec<f32>,
}

pub struct Analyzed {
    pub w: usize,
    pub h: usize,
    pub faces: Vec<FaceOut>,
}

pub async fn analyze(
    state: &Shared,
    bytes: Vec<u8>,
    want_embedding: bool,
    limit: usize,
    min_score: f32,
) -> ApiResult<Analyzed> {
    let engine = state.engine.clone();
    let sem = state.sem.clone();
    let permit = sem
        .acquire_owned()
        .await
        .map_err(|_| ApiError::internal("inference unavailable"))?;
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Analyzed> {
        let _permit = permit;
        let img = crate::imaging::load_oriented(&bytes)?;
        let rgb = RgbImage::from_dynamic(img);
        let mut dets = engine.detect(&rgb)?;
        if min_score > 0.0 {
            dets.retain(|d| d.score >= min_score);
        }
        sort_by_size(&mut dets);
        dets.truncate(limit.max(1));
        let mut faces = Vec::with_capacity(dets.len());
        for d in dets {
            let embedding = if want_embedding { engine.embed(&rgb, &d)? } else { Vec::new() };
            faces.push(FaceOut { det: d, embedding });
        }
        Ok(Analyzed { w: rgb.w, h: rgb.h, faces })
    })
    .await
    .map_err(|e| ApiError::internal(format!("inference task failed: {e}")))?;
    res.map_err(|e| ApiError::bad(format!("face processing failed: {e}")))
}

async fn read_files(mut mp: Multipart) -> ApiResult<Vec<Vec<u8>>> {
    let mut files = Vec::new();
    loop {
        let next = mp.next_field().await;
        let field = match next {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return Err(ApiError::bad(format!("invalid multipart body: {e}"))),
        };
        let name = field.name().unwrap_or("").to_string();
        let fname = field.file_name().map(|s| s.to_string());
        let ct = field.content_type().unwrap_or("").to_string();
        let is_file = fname.is_some() || name == "file" || name == "image" || ct.starts_with("image/");
        let data = field
            .bytes()
            .await
            .map_err(|e| ApiError::bad(format!("cannot read upload: {e}")))?;
        if is_file && !data.is_empty() {
            files.push(data.to_vec());
        }
    }
    if files.is_empty() {
        return Err(ApiError::bad("no image file uploaded (expected multipart field 'file')"));
    }
    Ok(files)
}

async fn db_ok(state: &AppState) -> bool {
    tokio::time::timeout(
        std::time::Duration::from_millis(1500),
        state.db.health(),
    )
    .await
    .map(|r| r.is_ok())
    .unwrap_or(false)
}

fn bbox_json(d: &Detection) -> Value {
    json!({
        "probability": round4(d.score),
        "x_min": d.x1.round() as i64,
        "y_min": d.y1.round() as i64,
        "x_max": d.x2.round() as i64,
        "y_max": d.y2.round() as i64,
    })
}

fn landmarks_json(d: &Detection) -> Value {
    let p = |i: usize| json!([[round2(d.landmarks[i][0]), round2(d.landmarks[i][1])]]);
    json!({
        "left_eye": p(0),
        "right_eye": p(1),
        "nose": p(2),
        "mouth_left": p(3),
        "mouth_right": p(4),
    })
}

fn round2(v: f32) -> f64 {
    (v * 100.0).round() as f64 / 100.0
}
fn round4(v: f32) -> f64 {
    (v * 10000.0).round() as f64 / 10000.0
}

fn similarity(dot: f32) -> f64 {
    round4(dot.clamp(0.0, 1.0) as f32)
}

// ---------------------------------------------------------------- storage

fn save_face_crop(state: &AppState, bytes: &[u8], det: &Detection, id: Uuid) -> anyhow::Result<String> {
    let img = crate::imaging::load_oriented(bytes)?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as i32, rgb.height() as i32);
    let pad = (det.w().max(det.h()) * 0.25) as i32;
    let x1 = ((det.x1 as i32) - pad).clamp(0, w - 1);
    let y1 = ((det.y1 as i32) - pad).clamp(0, h - 1);
    let x2 = ((det.x2 as i32) + pad).clamp(x1 + 1, w);
    let y2 = ((det.y2 as i32) + pad).clamp(y1 + 1, h);
    let crop = image::imageops::crop_imm(&rgb, x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32)
        .to_image();
    let thumb = image::DynamicImage::ImageRgb8(crop).resize(224, 224, image::imageops::FilterType::Triangle);
    let dir = PathBuf::from(&state.cfg.upload_dir);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{id}.jpg"));
    let mut f = std::fs::File::create(&path)?;
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, 88);
    enc.encode_image(&thumb)?;
    Ok(path.to_string_lossy().to_string())
}

// ---------------------------------------------------------------- API v1: status

pub async fn status(State(state): State<Shared>) -> Response {
    let db_ok = db_ok(&state).await;
    (
        if db_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
        Json(json!({
            "status": if db_ok { "OK" } else { "UNAVAILABLE" },
            "engine": state.engine.name(),
            "dim": state.engine.dim(),
            "database": if db_ok { "up" } else { "down" },
            "uptime_seconds": state.started.elapsed().as_secs(),
            "version": env!("CARGO_PKG_VERSION"),
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------- API v1: subjects

pub async fn subjects_list(State(state): State<Shared>, AuthApp(app): AuthApp) -> ApiResult<Json<Value>> {
    let subs = state.db.list_subjects(app.id).await?;
    let names: Vec<String> = subs.into_iter().map(|s| s.subject).collect();
    Ok(Json(json!({ "subjects": names })))
}

pub async fn subjects_create(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    let subject = body
        .get("subject")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("field 'subject' is required"))?;
    state.db.ensure_subject(app.id, &subject).await?;
    Ok((StatusCode::CREATED, Json(json!({ "subject": subject }))).into_response())
}

pub async fn subjects_delete(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Path(subject): Path<String>,
) -> ApiResult<Json<Value>> {
    let paths = state.db.delete_faces_of_subject(app.id, &subject).await?;
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
    let n = state.db.delete_subject(app.id, &subject).await?;
    if n == 0 {
        return Err(ApiError::not_found("subject not found"));
    }
    Ok(Json(json!({ "deleted": subject })))
}

// ---------------------------------------------------------------- API v1: faces

pub async fn faces_add(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Query(q): Query<HashMap<String, String>>,
    mp: Multipart,
) -> ApiResult<Response> {
    let subject = q
        .get("subject")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("query parameter 'subject' is required"))?;
    let files = read_files(mp).await?;
    let bytes = files.into_iter().next().unwrap();
    let analyzed = analyze(&state, bytes.clone(), true, 10, det_thr(&q)).await?;
    let Some(face) = analyzed.faces.into_iter().max_by(|a, b| {
        a.det.area().partial_cmp(&b.det.area()).unwrap_or(std::cmp::Ordering::Equal)
    }) else {
        return Err(ApiError::bad("no face detected in the uploaded image"));
    };
    let subject_id = state.db.ensure_subject(app.id, &subject).await?;
    let id = Uuid::new_v4();
    let path = save_face_crop(&state, &bytes, &face.det, id)?;
    let box_s = serde_json::to_string(&bbox_json(&face.det)).unwrap_or_default();
    let lm_s = serde_json::to_string(&landmarks_json(&face.det)).unwrap_or_default();
    state
        .db
        .insert_face(id, app.id, subject_id, &face.embedding, face.det.score, &state.engine.key, &box_s, &lm_s, &path)
        .await?;
    Ok((
        StatusCode::CREATED,
        Json(json!({ "image_id": id, "subject": subject })),
    )
        .into_response())
}

pub async fn faces_list(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let subject = q.get("subject").cloned();
    let page: i64 = q.get("page").and_then(|v| v.parse().ok()).unwrap_or(0);
    let size: i64 = q.get("size").and_then(|v| v.parse().ok()).unwrap_or(20).clamp(1, 100);
    let rows = state.db.list_faces(app.id, subject.as_deref(), page, size).await?;
    let faces: Vec<Value> = rows
        .into_iter()
        .map(|(id, subject, _)| json!({ "image_id": id, "subject": subject }))
        .collect();
    Ok(Json(json!({ "faces": faces, "page": page, "size": size })))
}

pub async fn faces_delete_subject(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let subject = q
        .get("subject")
        .cloned()
        .ok_or_else(|| ApiError::bad("query parameter 'subject' is required"))?;
    let paths = state.db.delete_faces_of_subject(app.id, &subject).await?;
    for p in &paths {
        let _ = std::fs::remove_file(p);
    }
    Ok(Json(json!({ "deleted_faces": paths.len(), "subject": subject })))
}

pub async fn faces_delete(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    match state.db.face(id).await? {
        Some(f) if f.application_id == app.id => {}
        _ => return Err(ApiError::not_found("face not found")),
    }
    if let Some(path) = state.db.delete_face(id).await? {
        let _ = std::fs::remove_file(path);
    }
    Ok(Json(json!({ "deleted": id })))
}

// ---------------------------------------------------------------- API v1: recognize / verify / detect

pub async fn recognize(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Query(q): Query<HashMap<String, String>>,
    mp: Multipart,
) -> ApiResult<Json<Value>> {
    let limit: usize = q.get("limit").and_then(|v| v.parse().ok()).unwrap_or(10).clamp(1, 50);
    let pred_count: usize = q
        .get("prediction_count")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, 10);
    let want_lm = q.get("return_landmarks").map(|v| v == "true").unwrap_or(false);
    let files = read_files(mp).await?;
    let bytes = files.into_iter().next().unwrap();
    let analyzed = analyze(&state, bytes, true, limit, det_thr(&q)).await?;
    let known = state.db.app_embeddings(app.id, &state.engine.key).await?;

    let mut result = Vec::new();
    for face in analyzed.faces {
        let mut scored: Vec<(String, f64)> = known
            .iter()
            .map(|(_, _, subject, emb)| (subject.clone(), similarity(cosine(&face.embedding, emb))))
            .filter(|(_, s)| *s >= state.cfg.match_threshold as f64)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(pred_count);
        let faces_json: Vec<Value> = scored
            .into_iter()
            .map(|(subject, sim)| json!({ "subject": subject, "similarity": sim }))
            .collect();
        let mut entry = json!({ "box": bbox_json(&face.det), "faces": faces_json });
        if want_lm {
            entry["landmarks"] = landmarks_json(&face.det);
        }
        result.push(entry);
    }
    Ok(Json(json!({ "result": result })))
}

pub async fn verify(
    State(state): State<Shared>,
    AuthApp(app): AuthApp,
    Path(image_id): Path<String>,
    Query(q): Query<HashMap<String, String>>,
    mp: Multipart,
) -> ApiResult<Json<Value>> {
    let image_id = Uuid::parse_str(&image_id)?;
    let limit: usize = q.get("limit").and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 10);
    let source = state.db.face(image_id).await?;
    let source = db::require(source, "face")?;
    if source.application_id != app.id {
        return Err(ApiError::not_found("face not found"));
    }
    let files = read_files(mp).await?;
    let bytes = files.into_iter().next().unwrap();
    let analyzed = analyze(&state, bytes, true, 1, det_thr(&q)).await?;
    let Some(face) = analyzed.faces.into_iter().next() else {
        return Err(ApiError::bad("no face detected in the uploaded image"));
    };
    let _ = app;
    let sim = similarity(cosine(&face.embedding, &source.embedding));
    let matches = if sim >= state.cfg.match_threshold as f64 {
        vec![json!({ "image_id": image_id, "similarity": sim })]
    } else {
        vec![]
    };
    let _ = limit;
    Ok(Json(json!({ "result": [{ "source_image_id": image_id, "face_matches": matches }] })))
}

pub async fn detect(
    State(state): State<Shared>,
    _auth: AuthApp,
    Query(q): Query<HashMap<String, String>>,
    mp: Multipart,
) -> ApiResult<Json<Value>> {
    let files = read_files(mp).await?;
    let bytes = files.into_iter().next().unwrap();
    let analyzed = analyze(&state, bytes, false, 50, det_thr(&q)).await?;
    let result: Vec<Value> = analyzed
        .faces
        .iter()
        .map(|f| json!({ "box": bbox_json(&f.det), "landmarks": landmarks_json(&f.det) }))
        .collect();
    Ok(Json(json!({ "result": result })))
}

// ---------------------------------------------------------------- admin / UI API

pub async fn ui_state(State(state): State<Shared>, _a: AdminAuth) -> ApiResult<Json<Value>> {
    let apps = state.db.list_apps().await?;
    let mut list = Vec::new();
    for app in apps {
        let (_, subjects, faces) = state.db.counts(app.id).await?;
        list.push(json!({
            "id": app.id,
            "name": app.name,
            "api_key": app.api_key,
            "subjects": subjects,
            "faces": faces,
        }));
    }
    Ok(Json(json!({
        "engine": state.engine.name(),
        "dim": state.engine.dim(),
        "match_threshold": state.cfg.match_threshold,
        "det_threshold": state.cfg.det_threshold,
        "applications": list,
        "version": env!("CARGO_PKG_VERSION"),
    })))
}

pub async fn ui_app_create(
    State(state): State<Shared>,
    _a: AdminAuth,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("field 'name' is required"))?;
    if state.db.app_by_name(&name).await?.is_some() {
        return Err(ApiError::bad("application name already exists"));
    }
    let app = state.db.create_app(&name).await?;
    Ok((StatusCode::CREATED, Json(json!({"id": app.id, "name": app.name, "api_key": app.api_key}))).into_response())
}

pub async fn ui_app_delete(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    let n = state.db.delete_app(id).await?;
    if n == 0 {
        return Err(ApiError::not_found("application not found"));
    }
    Ok(Json(json!({ "deleted": id })))
}

pub async fn ui_app_rotate(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    let key = state.db.rotate_key(id).await?;
    Ok(Json(json!({ "id": id, "api_key": key })))
}

pub async fn ui_subjects(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    let subs = state.db.list_subjects(id).await?;
    let list: Vec<Value> = subs
        .into_iter()
        .map(|s| json!({ "id": s.id, "subject": s.subject, "faces": s.faces }))
        .collect();
    Ok(Json(json!({ "subjects": list })))
}

pub async fn ui_subject_create(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    let id = Uuid::parse_str(&id)?;
    let subject = body
        .get("subject")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("field 'subject' is required"))?;
    state.db.ensure_subject(id, &subject).await?;
    Ok((StatusCode::CREATED, Json(json!({ "subject": subject }))).into_response())
}

pub async fn ui_subject_delete(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path((id, subject)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    let paths = state.db.delete_faces_of_subject(id, &subject).await?;
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
    let n = state.db.delete_subject(id, &subject).await?;
    if n == 0 {
        return Err(ApiError::not_found("subject not found"));
    }
    Ok(Json(json!({ "deleted": subject })))
}

pub async fn ui_faces(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    let page: i64 = q.get("page").and_then(|v| v.parse().ok()).unwrap_or(0);
    let size: i64 = q.get("size").and_then(|v| v.parse().ok()).unwrap_or(60).clamp(1, 200);
    let rows = state.db.list_faces(id, None, page, size).await?;
    let list: Vec<Value> = rows
        .into_iter()
        .map(|(fid, subject, _)| json!({ "id": fid, "subject": subject, "image_url": format!("/app/api/faces/{fid}/image") }))
        .collect();
    Ok(Json(json!({ "faces": list, "page": page, "size": size })))
}

pub async fn ui_face_image(
    State(state): State<Shared>,
    Path(id): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> ApiResult<Response> {
    match q.get("token") {
        Some(t) if *t == state.cfg.admin_token => {}
        _ => return Err(ApiError::unauthorized("missing or invalid token")),
    }
    let id = Uuid::parse_str(&id)?;
    let face = state.db.face(id).await?;
    let face = match face {
        Some(f) => f,
        None => return Err(ApiError::not_found("face not found")),
    };
    let bytes = std::fs::read(&face.file_path)
        .map_err(|_| ApiError::not_found("image file missing"))?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg")], bytes).into_response())
}

pub async fn ui_face_delete(
    State(state): State<Shared>,
    _a: AdminAuth,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let id = Uuid::parse_str(&id)?;
    if let Some(path) = state.db.delete_face(id).await? {
        let _ = std::fs::remove_file(path);
    }
    Ok(Json(json!({ "deleted": id })))
}

pub async fn ui_analyze(
    State(state): State<Shared>,
    _a: AdminAuth,
    Query(q): Query<HashMap<String, String>>,
    mp: Multipart,
) -> ApiResult<Json<Value>> {
    let app_id = q
        .get("app")
        .and_then(|s| Uuid::parse_str(s).ok())
        .ok_or_else(|| ApiError::bad("query parameter 'app' is required"))?;
    let want_lm = true;
    let files = read_files(mp).await?;
    let bytes = files[0].clone();
    let analyze_face = analyze(&state, bytes, true, 10, 0.0).await?;
    let known = if q.get("mode").map(|m| m == "recognize").unwrap_or(true) {
        state.db.app_embeddings(app_id, &state.engine.key).await?
    } else {
        Vec::new()
    };
    let mut faces = Vec::new();
    for f in &analyze_face.faces {
        let mut scored: Vec<(String, f64)> = known
            .iter()
            .map(|(_, _, s, e)| (s.clone(), similarity(cosine(&f.embedding, e))))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(3);
        let mut e = json!({
            "box": bbox_json(&f.det),
            "similarity": scored.first().map(|s| s.1).unwrap_or(0.0),
            "matches": scored.iter().map(|(s, v)| json!({"subject": s, "similarity": v})).collect::<Vec<_>>(),
        });
        if want_lm {
            e["landmarks"] = landmarks_json(&f.det);
        }
        faces.push(e);
    }
    Ok(Json(json!({
        "image": { "width": analyze_face.w, "height": analyze_face.h },
        "faces": faces,
        "threshold": state.cfg.match_threshold,
    })))
}

pub async fn ui_health(State(state): State<Shared>) -> Json<Value> {
    let db_ok = db_ok(&state).await;
    Json(json!({
        "ok": db_ok,
        "engine": state.engine.name(),
        "database": if db_ok { "up" } else { "down" },
        "uptime_seconds": state.started.elapsed().as_secs(),
    }))
}

pub async fn index() -> Response {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        crate::ui::INDEX_HTML,
    )
        .into_response()
}
