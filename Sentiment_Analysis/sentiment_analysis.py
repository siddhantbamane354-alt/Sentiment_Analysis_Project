
import pandas as pd
import matplotlib.pyplot as plt
import textblob 
import os

# Step 1: Get the current project folder
folder = os.path.dirname(os.path.abspath(__file__))

# Step 2: Load dataset
file_path = os.path.join(folder, "reviews.csv")

try:
    df = pd.read_csv(file_path)

    # Step 3: Check required column
    if "Review" not in df.columns:
        raise ValueError("CSV file must contain a column named Review")

    # Step 4: Create sentiment function
    def analyze_sentiment(text):
        polarity = textblob.TextBlob(str(text)).sentiment.polarity

        if polarity > 0:
            return "Positive"
        elif polarity < 0:
            return "Negative"
        else:
            return "Neutral"

    # Step 5: Apply sentiment analysis
    df["Sentiment"] = df["Review"].apply(analyze_sentiment)

    # Step 6: Display results
    print("\nSentiment Analysis Results:")
    print(df)

    # Step 7: Count sentiments
    sentiment_counts = df["Sentiment"].value_counts()

    print("\nSentiment Summary:")
    print(sentiment_counts)

    # Step 8: Create bar chart
    sentiment_counts.plot(
        kind="bar",
        title="Customer Sentiment Analysis",
        xlabel="Sentiment",
        ylabel="Number of Reviews"
    )

    plt.tight_layout()

    # Step 9: Save chart
    chart_path = os.path.join(folder, "sentiment_chart.png")
    plt.savefig(chart_path)

    # Step 10: Display chart
    plt.show()

    # Step 11: Save results
    output_path = os.path.join(folder, "sentiment_results.csv")
    df.to_csv(output_path, index=False)

    print("\nAnalysis completed successfully!")
    print("Chart saved:", chart_path)
    print("Results saved:", output_path)

except FileNotFoundError:
    print("ERROR: reviews.csv not found!")
    print("Keep reviews.csv in the same folder as this Python file.")

except Exception as e:
    print("ERROR:", e)
