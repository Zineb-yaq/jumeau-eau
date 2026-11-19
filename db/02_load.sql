INSERT INTO station (name, latitude, longitude, elevation_m, timezone)
VALUES ('Meknès - Plaine du Saïss', 33.8935, -5.5473, 550, 'Africa/Casablanca');

COPY weather_hourly FROM '/data/meteo_meknes_horaire_2015_2024.csv' CSV HEADER;
COPY weather_daily  FROM '/data/meteo_meknes_2015_2024.csv' CSV HEADER;
