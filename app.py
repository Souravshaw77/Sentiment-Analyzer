import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import streamlit as st
import plotly.express as px
from textblob import TextBlob

st.set_page_config(page_title="Sentiment + Social Analytics Dashboard", layout="wide")
st.title("Sentiment + Social Analytics Dashboard")
st.markdown("Visualize tweet sentiments and explore social insights.")


@st.cache_data
def load_data():
    df = pd.read_csv("Tweets.csv")
    df["tweet_length"] = df["text"].apply(lambda x: len(str(x)))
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
    sentiment_counts, x="Sentiment", y="Count", color="Sentiment",
    color_discrete_sequence=px.colors.qualitative.Pastel,
    title="Sentiment Frequency"
)
st.plotly_chart(fig, use_container_width=True)


st.subheader("Word Clouds by Sentiment")
cols = st.columns(len(df_filtered["sentiment"].unique()))
for i, sentiment in enumerate(df_filtered["sentiment"].unique()):
    text = " ".join(df_filtered[df_filtered["sentiment"] == sentiment]["selected_text"].astype(str))
    if text.strip():
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
        with cols[i]:
            try:
                st.image(wordcloud.to_array(), caption=f"{sentiment.capitalize()} Tweets", use_container_width=True)
            except TypeError:
                st.image(wordcloud.to_array(), caption=f"{sentiment.capitalize()} Tweets", width=400)


st.subheader("Tweet Length Analysis")
avg_length = df_filtered.groupby("sentiment")["tweet_length"].mean().reset_index()
fig2 = px.bar(
    avg_length, x="sentiment", y="tweet_length", color="sentiment",
    color_discrete_sequence=px.colors.qualitative.Bold,
    title="Average Tweet Length by Sentiment"
)
st.plotly_chart(fig2, use_container_width=True)


st.subheader("Topic-Level Sentiment (Simulated)")
df_filtered["hashtag"] = df_filtered["text"].str.extract(r"(\#\w+)", expand=False)
df_filtered["hashtag"].fillna("#general", inplace=True)
topic_sentiment = df_filtered.groupby(["hashtag", "sentiment"]).size().unstack(fill_value=0).reset_index()

fig3 = px.bar(
    topic_sentiment.melt(id_vars="hashtag", var_name="Sentiment", value_name="Count"),
    x="hashtag", y="Count", color="Sentiment", barmode="group",
    color_discrete_sequence=px.colors.qualitative.Prism,
    title="Topic-wise Sentiment Breakdown"
)
st.plotly_chart(fig3, use_container_width=True)


st.subheader("Insights Summary")
pos_count=sentiment_counts[sentiment_counts["Sentiment"]=="positive"]["Count"].sum()
neg_count=sentiment_counts[sentiment_counts["Sentiment"]=="negative"]["Count"].sum()
neu_count=sentiment_counts[sentiment_counts["Sentiment"]=="neutral"]["Count"].sum()
total = pos_count + neg_count + neu_count


if total > 0:
    pos_pct=(pos_count/total)*100
    neg_pct=(neg_count/total)*100
    neu_pct=(neu_count/total)*100

    st.markdown(f"""
    **Positive tweets:** {pos_pct:.1f}%  
    **Negative tweets:** {neg_pct:.1f}%  
    **Neutral tweets:** {neu_pct:.1f}%  

    **Interpretation:**  
    - Positive sentiment dominates if {pos_pct:.1f}% > 40%, suggesting an upbeat tone among users.  
    - Negative sentiment spikes often indicate complaints or trending issues worth investigating.  
    - Neutral tweets usually make up the balance — everyday chatter or factual statements.  
    """)
else:
    st.info("No tweets found for the selected filters.")


st.subheader("Custom Comment Sentiment Analyzer")
st.write("Enter one or more comments below (each on a new line) and analyze their sentiment — with key contributing words highlighted.")

user_input = st.text_area("Enter your comments here:")
if st.button("Analyze Sentiment"):
    if user_input.strip():
        comments = user_input.strip().split("\n")
        analysis_results = []

        for comment in comments:
            blob = TextBlob(comment)
            polarity = blob.sentiment.polarity
            if polarity > 0:
                sentiment = "Positive"
            elif polarity < 0:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"

            
            word_sentiments = []
            for word in blob.words:
                word_polarity=TextBlob(word).sentiment.polarity
                if word_polarity != 0:
                    word_sentiments.append((word, round(word_polarity, 3)))

            analysis_results.append({
                "Comment": comment,
                "Sentiment": sentiment,
                "Polarity": round(polarity, 3),
                "Key Words": ", ".join([f"{w} ({p})" for w, p in word_sentiments]) if word_sentiments else "No polarized words detected"
            })

        st.write("### Sentiment Results with Keyword Insights")
        st.dataframe(pd.DataFrame(analysis_results))
    else:
        st.warning("Please enter at least one comment before analyzing.")

with st.expander("Show Raw Dataset"):
    st.dataframe(df_filtered)
