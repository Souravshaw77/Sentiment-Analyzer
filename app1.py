import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import streamlit as st
import plotly.express as px
from textblob import TextBlob

st.set_page_config(page_title="Twitter Sentiment & Social Analytics", layout="wide")
st.title("Twitter Sentiment & Social Analytics Dashboard")
st.markdown("Analyze tweet sentiments, visualize social engagement, and explore emotional trends.")

@st.cache_data
def load_data():
    df = pd.read_csv("twitter_dataset.csv")
    df.dropna(subset=["Text"], inplace=True)
    df["tweet_length"] = df["Text"].apply(lambda x: len(str(x)))
    df["polarity"] = df["Text"].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df["sentiment"] = df["polarity"].apply(lambda x: "Positive" if x > 0.1 else ("Negative" if x < -0.1 else "Neutral"))
    return df

df = load_data()


st.sidebar.header("Controls")
sentiment_filter = st.sidebar.multiselect(
    "Filter by Sentiment:",
    options=df["sentiment"].unique(),
    default=df["sentiment"].unique()
)
df_filtered = df[df["sentiment"].isin(sentiment_filter)]


st.subheader("Sentiment Distribution")
sentiment_counts = df_filtered["sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]
fig = px.bar(
    sentiment_counts,
    x="Sentiment", y="Count",
    color="Sentiment",
    color_discrete_sequence=px.colors.qualitative.Safe,
    title="Sentiment Frequency Across Tweets"
)
st.plotly_chart(fig, use_container_width=True)


st.subheader("Word Clouds by Sentiment")
cols = st.columns(len(df_filtered["sentiment"].unique()))
for i, sentiment in enumerate(df_filtered["sentiment"].unique()):
    text = " ".join(df_filtered[df_filtered["sentiment"] == sentiment]["Text"].astype(str))
    if text.strip():
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
        with cols[i]:
            try:
                st.image(wordcloud.to_array(), caption=f"{sentiment} Tweets", use_container_width=True)
            except TypeError:
                st.image(wordcloud.to_array(), caption=f"{sentiment} Tweets", width=400)


st.subheader("Engagement Insights")
engagement = df_filtered.groupby("sentiment")[["Likes", "Retweets"]].mean().reset_index()
fig2 = px.bar(
    engagement, x="sentiment", y=["Likes", "Retweets"],
    barmode="group",
    title="Average Likes & Retweets by Sentiment",
    color_discrete_sequence=px.colors.qualitative.Vivid
)
st.plotly_chart(fig2, use_container_width=True)


st.subheader("Sentiment Over Time")
df_filtered["Timestamp"] = pd.to_datetime(df_filtered["Timestamp"], errors="coerce")
timeline = df_filtered.groupby([df_filtered["Timestamp"].dt.date, "sentiment"]).size().unstack(fill_value=0)
fig3 = px.line(
    timeline,
    x=timeline.index,
    y=timeline.columns,
    title="Daily Sentiment Trend Over Time"
)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("Dataset Summary & Key Insights")

total_tweets = len(df_filtered)
pos_count = (df_filtered["sentiment"]=="Positive").sum()
neg_count = (df_filtered["sentiment"]=="Negative").sum()
neu_count = (df_filtered["sentiment"]=="Neutral").sum()

pos_pct = (pos_count / total_tweets)*100 if total_tweets else 0
neg_pct = (neg_count / total_tweets)*100 if total_tweets else 0
neu_pct = (neu_count / total_tweets)*100 if total_tweets else 0

avg_likes = df_filtered["Likes"].mean()
avg_retweets = df_filtered["Retweets"].mean()

all_words = " ".join(df_filtered["Text"].astype(str)).split()
common_words = pd.Series(all_words).value_counts().head(5)

st.markdown(f"""
**Total Tweets Analyzed:** {total_tweets}  
**Average Likes per Tweet:** {avg_likes:.1f}  
**Average Retweets per Tweet:** {avg_retweets:.1f}  
""")

col1, col2, col3 = st.columns(3)
col1.metric("Positive Tweets", f"{pos_count}", f"{pos_pct:.1f}%")
col2.metric("Negative Tweets", f"{neg_count}", f"{neg_pct:.1f}%")
col3.metric("Neutral Tweets", f"{neu_count}", f"{neu_pct:.1f}%")

st.write("Summary Insights")
summary_text = ""

if pos_pct > 50:
    summary_text += "The overall tone of tweets is **overwhelmingly positive**, indicating general optimism or approval.\n\n"
elif neg_pct > 40:
    summary_text += "The sentiment trend is **mostly negative**, suggesting public criticism or dissatisfaction.\n\n"
else:
    summary_text += "Sentiment is **fairly balanced**, with both positive and negative opinions present.\n\n"

if avg_likes > avg_retweets:
    summary_text += f"Tweets tend to get **more likes** ({avg_likes:.1f} avg) than retweets ({avg_retweets:.1f} avg), meaning people engage passively more than they share.\n\n"
else:
    summary_text += f"Tweets get **more retweets** ({avg_retweets:.1f} avg) than likes ({avg_likes:.1f} avg), showing content with higher shareability.\n\n"

st.info(summary_text.strip())

st.markdown("Top 5 Common Words in Tweets")
for word, count in common_words.items():
    st.markdown(f"- **{word}** – {count} times")




st.subheader("Custom Comment Sentiment Analyzer")
st.write("Enter comments below (each on a new line) to get real-time sentiment predictions and keyword analysis.")

user_input = st.text_area("Your comments here:")
if st.button("Analyze Sentiment"):
    if user_input.strip():
        comments = user_input.strip().split("\n")
        analysis = []

        for comment in comments:
            blob = TextBlob(comment)
            polarity = blob.sentiment.polarity
            sentiment = "Positive" if polarity > 0.1 else ("Negative" if polarity < -0.1 else "Neutral")

            
            word_sentiments = []
            for word in blob.words:
                word_polarity = TextBlob(word).sentiment.polarity
                if word_polarity != 0:
                    word_sentiments.append((word, round(word_polarity, 3)))

            analysis.append({
                "Comment": comment,
                "Sentiment": sentiment,
                "Polarity": round(polarity, 3),
                "Key Words": ", ".join([f"{w} ({p})" for w, p in word_sentiments]) if word_sentiments else "No strongly polarized words"
            })

        st.write("Sentiment Results with Keyword Insights")
        st.dataframe(pd.DataFrame(analysis))
    else:
        st.warning("Please enter at least one comment to analyze.")

with st.expander("Show Raw Dataset"):
    st.dataframe(df_filtered)

