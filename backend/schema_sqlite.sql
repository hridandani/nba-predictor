create table if not exists teams (
  id text primary key,
  code text not null unique,
  name text not null unique,
  conference text,
  division text,
  city text,
  created_at text default current_timestamp
);

create table if not exists players (
  id text primary key,
  team_id text references teams(id),
  full_name text not null,
  first_name text,
  last_name text,
  position text,
  is_active integer default 1,
  created_at text default current_timestamp
);

create table if not exists games (
  id text primary key,
  season text not null,
  game_date text not null,
  tipoff_at text,
  status text,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  home_score integer,
  away_score integer,
  home_win integer,
  is_playoff integer default 0,
  round text,
  source text,
  created_at text default current_timestamp
);

create index if not exists idx_games_date on games(game_date);
create index if not exists idx_games_home_team on games(home_team_id);
create index if not exists idx_games_away_team on games(away_team_id);

create table if not exists team_game_stats (
  id integer primary key autoincrement,
  game_id text not null references games(id) on delete cascade,
  team_id text not null references teams(id),
  is_home integer not null,
  offensive_rating real,
  defensive_rating real,
  pace real,
  effective_fg_pct real,
  rebound_rate real,
  turnover_rate real,
  free_throw_rate real,
  assists integer,
  rebounds integer,
  steals integer,
  blocks integer,
  turnovers integer,
  points integer,
  created_at text default current_timestamp,
  unique (game_id, team_id)
);

create table if not exists player_game_stats (
  id integer primary key autoincrement,
  game_id text not null references games(id) on delete cascade,
  player_id text not null references players(id),
  team_id text not null references teams(id),
  minutes real,
  points integer,
  rebounds integer,
  assists integer,
  steals integer,
  blocks integer,
  turnovers integer,
  field_goal_attempts integer,
  field_goals_made integer,
  three_point_attempts integer,
  three_points_made integer,
  free_throw_attempts integer,
  free_throws_made integer,
  plus_minus integer,
  started integer,
  created_at text default current_timestamp,
  unique (game_id, player_id)
);

create table if not exists injury_reports (
  id integer primary key autoincrement,
  report_date text not null,
  game_id text references games(id) on delete set null,
  team_id text not null references teams(id),
  player_id text references players(id) on delete set null,
  player_name text not null,
  status text not null,
  reason text,
  source text,
  created_at text default current_timestamp
);

create table if not exists training_examples (
  id integer primary key autoincrement,
  game_id text not null unique references games(id) on delete cascade,
  season text not null,
  game_date text not null,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  offense_diff real,
  defense_diff real,
  pace_diff real,
  last_five_margin_diff real,
  last_five_wins_diff real,
  venue_diff real,
  injury_diff real,
  head_to_head_diff real,
  star_diff real,
  rest_diff real,
  back_to_back_diff real,
  three_in_four_diff real,
  games_last_seven_diff real,
  minutes_load_diff real,
  recent_points_for_diff real,
  recent_points_against_diff real,
  recent_total_diff real,
  scoring_volatility_diff real,
  effective_fg_diff real,
  rebound_rate_diff real,
  turnover_rate_diff real,
  free_throw_rate_diff real,
  assist_diff real,
  rebound_diff real,
  defensive_activity_diff real,
  turnover_count_diff real,
  home_win integer not null,
  created_at text default current_timestamp
);

create table if not exists predictions (
  id integer primary key autoincrement,
  game_id text references games(id) on delete set null,
  requested_at text default current_timestamp,
  requested_for_date text,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  predicted_winner_team_id text not null references teams(id),
  home_win_probability real,
  projected_home_score integer,
  projected_away_score integer,
  model_version text,
  source text
);
