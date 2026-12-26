import pandas as pd
df = pd.read_csv("data/netflix_titles.csv")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nColumn Names:")
print(df.columns)
print("\nDataset Information:")
df.info()
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df = df.drop_duplicates()
df['director'] = df['director'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')
df['rating'] = df['rating'].fillna('Unknown')
df['date_added'] = df['date_added'].fillna('Unknown')
df['duration'] = df['duration'].fillna('Unknown')
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
print("\nFinal Dataset Shape:")
print(df.shape)
print("\nData Cleaning Completed!")

print("\nContent Type Distribution:")
print(df['type'].value_counts())


print("\nTop 10 Countries:")
print(df['country'].value_counts().head(10))


print("\nTop 10 Genres:")
print(df['listed_in'].value_counts().head(10))


print("\nContent Release Year:")
print(df['release_year'].value_counts().head(10))


print("\nTotal Movies:")
print(df[df['type'] == 'Movie'].shape[0])

print("\nTotal TV Shows:")
print(df[df['type'] == 'TV Show'].shape[0])

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid", palette="husl")

colors = [
    '#E50914', '#8338EC', '#FF006E', 
    '#FF8C42', '#06D6A0', '#3A86FF',
    '#F7B801', '#9B5DE5', '#F15BB5',
    '#00B4D8'
]
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='type', hue='type', palette=['#E50914', '#8338EC'], legend=False)
plt.title('Netflix Movies vs TV Shows')
plt.xlabel('Content Type')
plt.ylabel('Number of Titles')
plt.savefig("graphs/graph1.png")
plt.show()


plt.figure(figsize=(10, 6))

top_genres = df['listed_in'].value_counts().head(10)

sns.barplot(x=top_genres.values, y=top_genres.index, hue=top_genres.index, palette='rocket', legend=False)

plt.title('Top 10 Netflix Genres')
plt.xlabel('Number of Titles')
plt.ylabel('Genres')

plt.tight_layout()
plt.savefig("graphs/graph2.png")
plt.show()

plt.figure(figsize=(12, 6))

year_counts = df['release_year'].value_counts().sort_index()

sns.lineplot(
    x=year_counts.index,
    y=year_counts.values,
    color='#E50914',
    marker='o',
    linewidth=2.5
)

plt.title('Netflix Content Release Year Analysis')
plt.xlabel('Release Year')
plt.ylabel('Number of Titles')

plt.tight_layout()
plt.savefig("graphs/graph3.png")
plt.show()

plt.figure(figsize=(10, 6))

rating_counts = df['rating'].value_counts().head(10)

sns.barplot(
    x=rating_counts.values,
    y=rating_counts.index,
    hue=rating_counts.index,
    palette='magma',
    legend=False
)

plt.title('Top 10 Netflix Content Ratings')
plt.xlabel('Number of Titles')
plt.ylabel('Content Rating')

plt.tight_layout()
plt.savefig("graphs/graph4.png")
plt.show()

plt.figure(figsize=(12, 6))

year_type = df.groupby(['release_year', 'type']).size().unstack(fill_value=0)

sns.lineplot(
    data=year_type,
    palette=['#E50914', '#8338EC'],
    linewidth=2.5
)

plt.title('Movies vs TV Shows Released Over the Years')
plt.xlabel('Release Year')
plt.ylabel('Number of Titles')

plt.legend(title='Content Type')
plt.tight_layout()
plt.savefig("graphs/graph5.png")
plt.show()

plt.figure(figsize=(12, 6))

country_counts = df['country'].dropna().str.split(', ').explode().value_counts().head(10)

sns.barplot(
    x=country_counts.values,
    y=country_counts.index,
    hue=country_counts.index,
    palette='Spectral',
    legend=False
)

plt.title('Top 10 Countries by Netflix Content')
plt.xlabel('Number of Titles')
plt.ylabel('Country')

plt.tight_layout()
plt.savefig("graphs/graph6.png")
plt.show()

movie_data = df[df['type'] == 'Movie'].copy()

movie_data['duration_minutes'] = movie_data['duration'].str.replace(' min', '', regex=False)

movie_data['duration_minutes'] = pd.to_numeric(
    movie_data['duration_minutes'], errors='coerce'
)

plt.figure(figsize=(10, 5))

sns.histplot(
    movie_data['duration_minutes'].dropna(),
    bins=30,
    kde=True,
    color='#FF006E',
    edgecolor='white',
    linewidth=1.2
)

plt.title('Netflix Movie Duration Distribution')
plt.xlabel('Duration (Minutes)')
plt.ylabel('Number of Movies')

plt.tight_layout()
plt.savefig("graphs/graph7.png")
plt.show()

tv_data = df[df['type'] == 'TV Show'].copy()

tv_data['seasons'] = tv_data['duration'].str.replace(
    ' Seasons', '', regex=False
).str.replace(' Season', '', regex=False)

tv_data['seasons'] = pd.to_numeric(
    tv_data['seasons'], errors='coerce'
)

season_counts = tv_data['seasons'].value_counts().sort_index()

plt.figure(figsize=(9, 5))

sns.barplot(
    x=season_counts.index,
    y=season_counts.values,
    hue=season_counts.index,
    palette='viridis',
    legend=False
)

plt.title('Netflix TV Shows by Number of Seasons')
plt.xlabel('Number of Seasons')
plt.ylabel('Number of TV Shows')

plt.tight_layout()
plt.savefig("graphs/graph8.png")
plt.show()

df['date_added'] = pd.to_datetime(
    df['date_added'].astype(str).str.strip(),
    errors='coerce'
)

year_added = df['date_added'].dt.year.value_counts().sort_index()

plt.figure(figsize=(12, 5))

plt.plot(
    year_added.index,
    year_added.values,
    color='#E50914',
    marker='o',
    linewidth=3,
    markersize=7,
    markerfacecolor='#F7B801'
)

plt.title('Netflix Content Added Over the Years')
plt.xlabel('Year')
plt.ylabel('Number of Titles')

plt.tight_layout()
plt.savefig("graphs/graph9.png")
plt.show()

month_added = df['date_added'].dt.month.value_counts().sort_index()

month_names = [
    'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'
]

plt.figure(figsize=(10, 5))

plt.bar(
    month_names,
    [month_added.get(i, 0) for i in range(1, 13)],
    color=colors,
    edgecolor='white',
    linewidth=1.2
)

plt.title('Netflix Content Added by Month')
plt.xlabel('Month')
plt.ylabel('Number of Titles')

plt.tight_layout()
plt.savefig("graphs/graph10.png")
plt.show()



print("\n========== PROJECT INSIGHTS ==========")

print("\n1. Total Netflix Content:", len(df))

type_counts = df['type'].value_counts()
print("\n2. Content Distribution:")
print(type_counts)


country_insights = (
    df['country']
    .dropna()
    .str.split(', ')
    .explode()
)
country_insights = country_insights[country_insights != 'Unknown']
print("\n3. Top Content Producing Country:")
print(country_insights.value_counts().head(1))


genre_insights = (
    df['listed_in']
    .dropna()
    .str.split(', ')
    .explode()
)
print("\n4. Most Common Genre:")
print(genre_insights.value_counts().head(1))

movie_durations = pd.to_numeric(
    df.loc[df['type'] == 'Movie', 'duration']
    .str.replace(' min', '', regex=False),
    errors='coerce'
)
print("\n5. Average Movie Duration:",
      round(movie_durations.mean(), 2), "minutes")


print("\n6. Most Common Content Rating:")
print(df['rating'].value_counts().head(1))

print("\n========== END OF INSIGHTS ==========")