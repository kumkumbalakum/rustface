mod api;
mod config;
mod db;
mod engine;
mod imaging;
mod ui;

use anyhow::Result;
use axum::routing::{delete, get, post};
use axum::Router;
use config::Config;
use engine::ops::cosine;
use engine::pipeline::Pipeline;
use engine::{FaceEngine, RgbImage};
use std::net::SocketAddr;
use std::sync::Arc;
use tower_http::cors::{Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

fn app_state(cfg: Config, db: db::Db, engine: Pipeline) -> api::Shared {
    Arc::new(api::AppState {
        db,
        engine: Arc::new(engine),
        sem: Arc::new(tokio::sync::Semaphore::new(2)),
        started: std::time::Instant::now(),
        cfg,
    })
}

fn router(state: api::Shared) -> Router {
    Router::new()
        .route("/", get(api::index))
        .route("/app", get(api::index))
        .route("/api/v1/status", get(api::status))
        .route(
            "/api/v1/recognition/subjects",
            get(api::subjects_list).post(api::subjects_create),
        )
        .route(
            "/api/v1/recognition/subjects/{subject}",
            delete(api::subjects_delete),
        )
        .route(
            "/api/v1/recognition/faces",
            post(api::faces_add)
                .get(api::faces_list)
                .delete(api::faces_delete_subject),
        )
        .route("/api/v1/recognition/faces/{id}", delete(api::faces_delete))
        .route("/api/v1/recognition/recognize", post(api::recognize))
        .route(
            "/api/v1/recognition/faces/{id}/verify",
            post(api::verify),
        )
        .route("/api/v1/detection/detect", post(api::detect))
        .route("/app/api/state", get(api::ui_state))
        .route("/app/api/apps", post(api::ui_app_create))
        .route("/app/api/apps/{id}", delete(api::ui_app_delete))
        .route("/app/api/apps/{id}/rotate", post(api::ui_app_rotate))
        .route(
            "/app/api/apps/{id}/subjects",
            get(api::ui_subjects).post(api::ui_subject_create),
        )
        .route(
            "/app/api/apps/{id}/subjects/{subject}",
            delete(api::ui_subject_delete),
        )
        .route("/app/api/apps/{id}/faces", get(api::ui_faces))
        .route(
            "/app/api/faces/{id}",
            delete(api::ui_face_delete).get(api::ui_face_image),
        )
        .route("/app/api/faces/{id}/image", get(api::ui_face_image))
        .route("/app/api/analyze", post(api::ui_analyze))
        .route("/app/api/health", get(api::ui_health))
        .fallback(|| async { api::ApiError::not_found("route not found") })
        .layer(RequestBodyLimitLayer::new(25 * 1024 * 1024))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn serve(cfg: Config) -> Result<()> {
    let addr: SocketAddr = cfg.listen.parse()?;
    let db = db::Db::connect(&cfg.database_url).await?;
    let default_app = db.ensure_default_app().await?;
    tracing::info!("application '{}' ready (id {})", default_app.name, default_app.id);

    let cfg_for_engine = cfg.clone();
    let engine = tokio::task::spawn_blocking(move || -> Result<Pipeline> {
        let env = ort_env("rustface")?;
        Pipeline::build(&env, &cfg_for_engine)
    })
    .await??;
    tracing::info!(
        "engine {} loaded, embedding dim {}",
        engine.name(),
        engine.dim()
    );

    let state = app_state(cfg, db, engine);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("rustface listening on http://{addr}");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn ort_env(name: &str) -> Result<ort::environment::Environment> {
    let lib = std::env::var("RF_ORT_LIB")
        .unwrap_or_else(|_| "/opt/rustface/lib/libonnxruntime.so".to_string());
    ort::init_from(&lib)
        .map_err(|e| anyhow::anyhow!("cannot load onnxruntime from {lib}: {e}"))?
        .with_name(name)
        .build()
        .map_err(|e| anyhow::anyhow!("cannot init onnxruntime environment: {e}"))
}

fn align_dump(cfg: &Config, path: &str, out: &str, engine_override: Option<String>) -> Result<()> {
    let mut cfg = cfg.clone();
    if let Some(e) = engine_override {
        cfg.engine = e;
    }
    let env = ort_env("rustface-align")?;
    let pipeline = Pipeline::build(&env, &cfg)?;
    let img = load_image(path)?;
    let mut dets = pipeline.detect(&img)?;
    engine::pipeline::sort_by_size(&mut dets);
    let d = dets.first().ok_or_else(|| anyhow::anyhow!("no face in {path}"))?;
    println!(
        "det score={:.3} box=({:.1},{:.1})-({:.1},{:.1})",
        d.score, d.x1, d.y1, d.x2, d.y2
    );
    for (i, p) in d.landmarks.iter().enumerate() {
        println!("lm{i}=({:.1},{:.1})", p[0], p[1]);
    }
    let aligned = engine::ops::align_face(&img, &d.landmarks, 112);
    let im = image::RgbImage::from_raw(112, 112, aligned).ok_or_else(|| anyhow::anyhow!("bad buffer"))?;
    let big = image::imageops::resize(&im, 336, 336, image::imageops::FilterType::Nearest);
    big.save(out)?;
    println!("wrote {out}");
    Ok(())
}

fn load_image(path: &str) -> Result<RgbImage> {
    let bytes = std::fs::read(path)?;
    let img = imaging::load_oriented(&bytes)?;
    Ok(RgbImage::from_dynamic(img))
}

fn probe(cfg: &Config, path: &str, engine_override: Option<String>) -> Result<()> {
    let mut cfg = cfg.clone();
    if let Some(e) = engine_override {
        cfg.engine = e;
    }
    let env = ort_env("rustface-probe")?;
    let pipeline = Pipeline::build(&env, &cfg)?;
    let img = load_image(path)?;
    let dets = pipeline.detect(&img)?;
    println!(
        "engine={} dim={} image={}x{} faces={}",
        pipeline.name(),
        pipeline.dim(),
        img.w,
        img.h,
        dets.len()
    );
    for (i, d) in dets.iter().enumerate() {
        let emb = pipeline.embed(&img, d)?;
        println!(
            "face#{i} score={:.4} box=({:.1},{:.1})-({:.1},{:.1}) lm0=({:.1},{:.1}) emb_dim={} emb0={:.4}",
            d.score,
            d.x1,
            d.y1,
            d.x2,
            d.y2,
            d.landmarks[0][0],
            d.landmarks[0][1],
            emb.len(),
            emb.first().copied().unwrap_or(0.0)
        );
    }
    Ok(())
}

fn compare(cfg: &Config, a: &str, b: &str, engine_override: Option<String>) -> Result<()> {
    let mut cfg = cfg.clone();
    if let Some(e) = engine_override {
        cfg.engine = e;
    }
    let env = ort_env("rustface-compare")?;
    let pipeline = Pipeline::build(&env, &cfg)?;
    let face_emb = |p: &str| -> Result<Vec<f32>> {
        let img = load_image(p)?;
        let mut dets = pipeline.detect(&img)?;
        engine::pipeline::sort_by_size(&mut dets);
        let d = dets.first().ok_or_else(|| anyhow::anyhow!("no face in {p}"))?;
        pipeline.embed(&img, d)
    };
    let ea = face_emb(a)?;
    let eb = face_emb(b)?;
    println!("cosine={:.4}", cosine(&ea, &eb));
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "rustface=info,tower_http=warn".into()),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    let cfg_path = std::env::var("RF_CONFIG").unwrap_or_else(|_| "/opt/rustface/config.toml".to_string());
    let cfg = Config::load(&cfg_path)?;

    match args.get(1).map(|s| s.as_str()) {
        Some("probe") => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: rustface probe <image> [engine]"))?;
            probe(&cfg, path, args.get(3).cloned())
        }
        Some("compare") => {
            let (a, b) = (
                args.get(2).ok_or_else(|| anyhow::anyhow!("usage: rustface compare <a.jpg> <b.jpg> [engine]"))?,
                args.get(3).ok_or_else(|| anyhow::anyhow!("usage: rustface compare <a.jpg> <b.jpg> [engine]"))?,
            );
            compare(&cfg, a, b, args.get(4).cloned())
        }
        Some("align") => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: rustface align <image> <out.png> [engine]"))?;
            let out = args.get(3).ok_or_else(|| anyhow::anyhow!("usage: rustface align <image> <out.png> [engine]"))?;
            align_dump(&cfg, path, out, args.get(4).cloned())
        }
        Some("check") => {
            let env = ort_env("rustface-check")?;
            let pipeline = Pipeline::build(&env, &cfg)?;
            println!("ok: {} dim={}", pipeline.name(), pipeline.dim());
            Ok(())
        }
        _ => serve(cfg).await,
    }
}
