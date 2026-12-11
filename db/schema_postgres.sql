-- Schéma météo du jumeau décisionnel (version PostgreSQL)

CREATE TABLE IF NOT EXISTS station (
    station_id   SERIAL PRIMARY KEY,
    name         VARCHAR(100) NOT NULL,
    latitude     REAL NOT NULL,
    longitude    REAL NOT NULL,
    elevation_m  REAL,
    timezone     VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS weather_daily (
    station_id                    INTEGER NOT NULL REFERENCES station(station_id),
    date                          DATE    NOT NULL,
    temperature_2m_max            REAL,   -- °C
    temperature_2m_min            REAL,   -- °C
    temperature_2m_mean           REAL,   -- °C
    precipitation_sum             REAL,   -- mm
    rain_sum                      REAL,   -- mm
    precipitation_hours           INTEGER,-- h
    relative_humidity_2m_mean     INTEGER,-- %
    wind_speed_10m_max            REAL,   -- km/h
    shortwave_radiation_sum       REAL,   -- MJ/m²
    sunshine_duration_h           REAL,   -- h (rayonnement > 120 W/m²)
    et0_fao_evapotranspiration    REAL,   -- mm (FAO-56 Penman-Monteith)
    soil_moisture_0_to_7cm_mean   REAL,   -- m³/m³
    soil_moisture_7_to_28cm_mean  REAL,   -- m³/m³
    data_source                   VARCHAR(30) NOT NULL, -- 'synthetic_v1' ou 'open-meteo_era5'
    PRIMARY KEY (station_id, date)
);

CREATE TABLE IF NOT EXISTS weather_hourly (
    station_id                  INTEGER   NOT NULL REFERENCES station(station_id),
    time_utc                    TIMESTAMP NOT NULL,  -- UTC, Meknès = UTC+1 hors Ramadan
    temperature_2m              REAL,     -- °C
    relative_humidity_2m        INTEGER,  -- %
    dew_point_2m                REAL,     -- °C
    precipitation               REAL,     -- mm
    rain                        REAL,     -- mm
    wind_speed_10m              REAL,     -- km/h
    wind_direction_10m          INTEGER,  -- degrés
    shortwave_radiation         REAL,     -- W/m²
    et0_fao_evapotranspiration  REAL,     -- mm/h (FAO-56 horaire)
    soil_moisture_0_to_7cm      REAL,     -- m³/m³
    soil_moisture_7_to_28cm     REAL,     -- m³/m³
    data_source                 VARCHAR(30) NOT NULL,
    PRIMARY KEY (station_id, time_utc)
);

CREATE INDEX IF NOT EXISTS idx_hourly_time ON weather_hourly(time_utc);
CREATE INDEX IF NOT EXISTS idx_weather_date ON weather_daily(date);

-- Agrégat hebdomadaire : la recommandation du jumeau est hebdomadaire
CREATE OR REPLACE VIEW weather_weekly AS
SELECT
    station_id,
    EXTRACT(ISOYEAR FROM date)::int AS year,
    EXTRACT(WEEK FROM date)::int    AS week,
    MIN(date)                       AS week_start,
    ROUND(AVG(temperature_2m_max)::numeric, 1)          AS tmax_avg,
    ROUND(AVG(temperature_2m_min)::numeric, 1)          AS tmin_avg,
    ROUND(SUM(precipitation_sum)::numeric, 1)           AS precip_total_mm,
    ROUND(SUM(et0_fao_evapotranspiration)::numeric, 1)  AS et0_total_mm,
    ROUND((SUM(precipitation_sum) - SUM(et0_fao_evapotranspiration))::numeric, 1) AS bilan_climatique_mm,
    ROUND(AVG(soil_moisture_0_to_7cm_mean)::numeric, 3) AS sm_surface_avg
FROM weather_daily
GROUP BY station_id, EXTRACT(ISOYEAR FROM date), EXTRACT(WEEK FROM date);

-- Mesures des capteurs de parcelle (contrat MQTT : iot/contrat.py).
-- Créée aussi automatiquement par iot/stockage.py si la base existe déjà.
CREATE TABLE IF NOT EXISTS sensor_reading (
    parcelle  VARCHAR(40) NOT NULL,
    capteur   VARCHAR(40) NOT NULL,   -- sol_<N>cm, compteur, pluvio, station_vent, station_hr
    time_utc  TIMESTAMP   NOT NULL,
    valeur    DOUBLE PRECISION NOT NULL,
    unite     VARCHAR(10) NOT NULL,   -- m3/m3, m3 ou mm
    batterie  DOUBLE PRECISION,       -- V
    PRIMARY KEY (parcelle, capteur, time_utc)
);
