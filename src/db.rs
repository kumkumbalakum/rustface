use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use sqlx::{PgPool, Row};
use uuid::Uuid;

#[derive(Clone)]
pub struct Db {
    pub pool: PgPool,
}

#[derive(Clone, Debug)]
pub struct App {
    pub id: Uuid,
    pub name: String,
    pub api_key: String,
}

#[derive(Clone, Debug)]
pub struct Subject {
    pub id: Uuid,
    pub subject: String,
    pub faces: i64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct FaceRow {
    pub id: Uuid,
    pub application_id: Uuid,
    pub subject_id: Uuid,
    pub subject: String,
    pub embedding: Vec<f32>,
    pub det_score: f32,
    pub file_path: String,
    pub created_at: DateTime<Utc>,
}

pub fn encode_embedding(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn decode_embedding(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl Db {
    pub async fn connect(url: &str) -> Result<Self> {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(10)
            .acquire_timeout(std::time::Duration::from_secs(10))
            .connect(url)
            .await?;
        let db = Self { pool };
        db.migrate().await?;
        Ok(db)
    }

    pub async fn migrate(&self) -> Result<()> {
        let stmts = [
            "CREATE TABLE IF NOT EXISTS applications (
                id uuid PRIMARY KEY,
                name text UNIQUE NOT NULL,
                api_key text UNIQUE NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now()
            )",
            "CREATE TABLE IF NOT EXISTS subjects (
                id uuid PRIMARY KEY,
                application_id uuid NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
                subject text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                UNIQUE (application_id, subject)
            )",
            "CREATE TABLE IF NOT EXISTS faces (
                id uuid PRIMARY KEY,
                application_id uuid NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
                subject_id uuid NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
                embedding bytea NOT NULL,
                dim integer NOT NULL,
                model text NOT NULL DEFAULT '',
                det_score real NOT NULL,
                box text NOT NULL,
                landmarks text NOT NULL,
                file_path text NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now()
            )",
            "ALTER TABLE faces ADD COLUMN IF NOT EXISTS model text NOT NULL DEFAULT ''",
            "CREATE INDEX IF NOT EXISTS idx_faces_app ON faces(application_id)",
            "CREATE INDEX IF NOT EXISTS idx_faces_model ON faces(application_id, model)",
            "CREATE INDEX IF NOT EXISTS idx_faces_subject ON faces(subject_id)",
        ];
        for s in stmts {
            sqlx::query(s).execute(&self.pool).await?;
        }
        Ok(())
    }

    pub async fn ensure_default_app(&self) -> Result<App> {
        if let Some(app) = self.app_by_name("default").await? {
            return Ok(app);
        }
        self.create_app("default").await
    }

    pub async fn create_app(&self, name: &str) -> Result<App> {
        let id = Uuid::new_v4();
        let key = new_api_key();
        sqlx::query("INSERT INTO applications (id, name, api_key) VALUES ($1, $2, $3)")
            .bind(id)
            .bind(name)
            .bind(&key)
            .execute(&self.pool)
            .await?;
        Ok(App { id, name: name.to_string(), api_key: key })
    }

    pub async fn list_apps(&self) -> Result<Vec<App>> {
        let rows = sqlx::query("SELECT id, name, api_key FROM applications ORDER BY created_at ASC")
            .fetch_all(&self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .map(|r| App {
                id: r.get("id"),
                name: r.get("name"),
                api_key: r.get("api_key"),
            })
            .collect())
    }

    pub async fn app_by_name(&self, name: &str) -> Result<Option<App>> {
        let row = sqlx::query("SELECT id, name, api_key FROM applications WHERE name = $1")
            .bind(name)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.map(|r| App {
            id: r.get("id"),
            name: r.get("name"),
            api_key: r.get("api_key"),
        }))
    }


    pub async fn app_by_key(&self, key: &str) -> Result<Option<App>> {
        let row = sqlx::query("SELECT id, name, api_key FROM applications WHERE api_key = $1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.map(|r| App {
            id: r.get("id"),
            name: r.get("name"),
            api_key: r.get("api_key"),
        }))
    }

    pub async fn delete_app(&self, id: Uuid) -> Result<u64> {
        let res = sqlx::query("DELETE FROM applications WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    pub async fn rotate_key(&self, id: Uuid) -> Result<String> {
        let key = new_api_key();
        sqlx::query("UPDATE applications SET api_key = $1 WHERE id = $2")
            .bind(&key)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(key)
    }

    pub async fn list_subjects(&self, app: Uuid) -> Result<Vec<Subject>> {
        let rows = sqlx::query(
            "SELECT s.id, s.subject, (SELECT count(*) FROM faces f WHERE f.subject_id = s.id) AS faces
             FROM subjects s WHERE s.application_id = $1 ORDER BY s.created_at ASC",
        )
        .bind(app)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| Subject {
                id: r.get("id"),
                subject: r.get("subject"),
                faces: r.get("faces"),
            })
            .collect())
    }

    pub async fn subject_id(&self, app: Uuid, subject: &str) -> Result<Option<Uuid>> {
        let row = sqlx::query("SELECT id FROM subjects WHERE application_id = $1 AND subject = $2")
            .bind(app)
            .bind(subject)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row.map(|r| r.get("id")))
    }

    pub async fn ensure_subject(&self, app: Uuid, subject: &str) -> Result<Uuid> {
        if let Some(id) = self.subject_id(app, subject).await? {
            return Ok(id);
        }
        let id = Uuid::new_v4();
        sqlx::query("INSERT INTO subjects (id, application_id, subject) VALUES ($1, $2, $3)")
            .bind(id)
            .bind(app)
            .bind(subject)
            .execute(&self.pool)
            .await?;
        Ok(id)
    }

    pub async fn delete_subject(&self, app: Uuid, subject: &str) -> Result<u64> {
        let res = sqlx::query("DELETE FROM subjects WHERE application_id = $1 AND subject = $2")
            .bind(app)
            .bind(subject)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    pub async fn insert_face(
        &self,
        id: Uuid,
        app: Uuid,
        subject_id: Uuid,
        embedding: &[f32],
        det_score: f32,
        model: &str,
        box_json: &str,
        landmarks_json: &str,
        file_path: &str,
    ) -> Result<Uuid> {
        sqlx::query(
            "INSERT INTO faces (id, application_id, subject_id, embedding, dim, det_score, model, box, landmarks, file_path)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
        )
        .bind(id)
        .bind(app)
        .bind(subject_id)
        .bind(encode_embedding(embedding))
        .bind(embedding.len() as i32)
        .bind(det_score)
        .bind(model)
        .bind(box_json)
        .bind(landmarks_json)
        .bind(file_path)
        .execute(&self.pool)
        .await?;
        Ok(id)
    }

    pub async fn list_faces(
        &self,
        app: Uuid,
        subject: Option<&str>,
        page: i64,
        size: i64,
    ) -> Result<Vec<(Uuid, String, String)>> {
        let rows = if let Some(subject) = subject {
            sqlx::query(
                "SELECT f.id, s.subject, f.file_path FROM faces f JOIN subjects s ON s.id = f.subject_id
                 WHERE f.application_id = $1 AND s.subject = $2 ORDER BY f.created_at DESC LIMIT $3 OFFSET $4",
            )
            .bind(app)
            .bind(subject)
            .bind(size)
            .bind(page * size)
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query(
                "SELECT f.id, s.subject, f.file_path FROM faces f JOIN subjects s ON s.id = f.subject_id
                 WHERE f.application_id = $1 ORDER BY f.created_at DESC LIMIT $2 OFFSET $3",
            )
            .bind(app)
            .bind(size)
            .bind(page * size)
            .fetch_all(&self.pool)
            .await?
        };
        Ok(rows
            .into_iter()
            .map(|r| (r.get("id"), r.get("subject"), r.get("file_path")))
            .collect())
    }

    pub async fn app_embeddings(
        &self,
        app: Uuid,
        model: &str,
    ) -> Result<Vec<(Uuid, Uuid, String, Vec<f32>)>> {
        let rows = sqlx::query(
            "SELECT f.id, f.subject_id, s.subject, f.embedding FROM faces f JOIN subjects s ON s.id = f.subject_id
             WHERE f.application_id = $1 AND f.model = $2",
        )
        .bind(app)
        .bind(model)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let emb: Vec<u8> = r.get("embedding");
                (r.get("id"), r.get("subject_id"), r.get("subject"), decode_embedding(&emb))
            })
            .collect())
    }

    pub async fn face(&self, id: Uuid) -> Result<Option<FaceRow>> {
        let row = sqlx::query(
            "SELECT f.id, f.application_id, f.subject_id, s.subject, f.embedding, f.det_score::float4 AS det_score, f.file_path, f.created_at
             FROM faces f JOIN subjects s ON s.id = f.subject_id WHERE f.id = $1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| {
            let emb: Vec<u8> = r.get("embedding");
            FaceRow {
                id: r.get("id"),
                application_id: r.get("application_id"),
                subject_id: r.get("subject_id"),
                subject: r.get("subject"),
                embedding: decode_embedding(&emb),
                det_score: r.get("det_score"),
                file_path: r.get("file_path"),
                created_at: r.get("created_at"),
            }
        }))
    }

    pub async fn delete_face(&self, id: Uuid) -> Result<Option<String>> {
        let row = sqlx::query("SELECT file_path FROM faces WHERE id = $1")
            .bind(id)
            .fetch_optional(&self.pool)
            .await?;
        let path: Option<String> = row.map(|r| r.get("file_path"));
        sqlx::query("DELETE FROM faces WHERE id = $1")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(path)
    }

    pub async fn delete_faces_of_subject(&self, app: Uuid, subject: &str) -> Result<Vec<String>> {
        let rows = sqlx::query(
            "SELECT f.file_path FROM faces f JOIN subjects s ON s.id = f.subject_id
             WHERE f.application_id = $1 AND s.subject = $2",
        )
        .bind(app)
        .bind(subject)
        .fetch_all(&self.pool)
        .await?;
        let paths: Vec<String> = rows.into_iter().map(|r| r.get("file_path")).collect();
        sqlx::query(
            "DELETE FROM faces WHERE application_id = $1 AND subject_id IN
             (SELECT id FROM subjects WHERE application_id = $1 AND subject = $2)",
        )
        .bind(app)
        .bind(subject)
        .execute(&self.pool)
        .await?;
        Ok(paths)
    }

    pub async fn counts(&self, app: Uuid) -> Result<(i64, i64, i64)> {
        let subjects: i64 =
            sqlx::query("SELECT count(*) AS n FROM subjects WHERE application_id = $1")
                .bind(app)
                .fetch_one(&self.pool)
                .await?
                .get("n");
        let faces: i64 = sqlx::query("SELECT count(*) AS n FROM faces WHERE application_id = $1")
            .bind(app)
            .fetch_one(&self.pool)
            .await?
            .get("n");
        let apps: i64 = sqlx::query("SELECT count(*) AS n FROM applications")
            .fetch_one(&self.pool)
            .await?
            .get("n");
        Ok((apps, subjects, faces))
    }

    pub async fn health(&self) -> Result<()> {
        sqlx::query("SELECT 1").execute(&self.pool).await?;
        Ok(())
    }

}

pub fn new_api_key() -> String {
    let a = Uuid::new_v4().simple().to_string();
    let b = Uuid::new_v4().simple().to_string();
    format!("{a}{b}")
}

pub fn require<T>(v: Option<T>, what: &str) -> Result<T> {
    v.ok_or_else(|| anyhow!("{what} not found"))
}
