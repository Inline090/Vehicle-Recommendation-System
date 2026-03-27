# Scalable Hybrid Travel Recommendation System: A Big Data Approach

## Introduction
The rapid expansion of the global tourism industry has led to an overwhelming number of choices for travelers seeking personalized experiences. To address this information overload, this project presents a highly scalable, hybrid travel recommendation system. The system integrates robust Content-Based Filtering with advanced Collaborative Filtering techniques to deliver highly tailored destination recommendations based on intricate user constraints such as budget, preferred climate, and travel categorization.

## Big Data Technologies
The project leverages the power of PySpark running on the scalable Databricks platform.
- **Apache Spark (PySpark):** Utilized as the core distributed data processing engine, enabling the mathematical modeling and filtering of large-scale matrices in-memory.
- **Spark MLlib:** The highly optimized machine learning library of Apache Spark, utilized specifically to instantiate the Alternating Least Squares (ALS) algorithm for parallelized collaborative filtering.
- **Databricks:** Provides the collaborative notebook environment and cluster computing infrastructure necessary to process rapid queries and interactive widgets seamlessly.

## System Architecture
The system architecture follows a distinct hybrid data processing pipeline:
1. **Data Ingestion:** The primary destination catalog is loaded into a Spark DataFrame framework, maintaining schema integrity across 17 distinct geographical and financial properties.
2. **Interaction Simulation Layer:** To fuel the matrix factorization engine, the system structurally generates 15,000 synthetic traveler-rating interactions dynamically using random distribution seeds across a base of 1,000 programmatic user profiles.
3. **Filtering Engine:** Applies cascading DataFrame boolean logic (`.filter()`) to narrow the primary dataset against four core multidimensional constraints (Budget, Climate, Travel Type, Season). 
4. **Recommendation Engine:** A trained Spark MLlib ALS model cross-joins the filtered dimensional subsets with the active user profile, predicting quantitative ratings and ranking the top 15 mathematically optimal destinations.

## Dataset Description
The project relies on the holistic [ds1_grok.csv](file:///d:/Code/Projects/Vehicle%20recommendation%20System/dataset/ds1_grok.csv) dataset, which contains 2,000 structurally rich global travel destinations. 
The schema provides 17 columns per destination, ranging from categorical insights (Country, Continent, Climate, Travel Type, Best Season) to strict numerical boundaries (Average Cost USD per day, Stay Duration, Average Temperature) and qualitative ratings (Safety Rating, Popularity Score).

## Methodology (ALS)
At the core of the recommendation pipeline lies the **Alternating Least Squares (ALS)** algorithm, a matrix factorization approach widely used in Collaborative Filtering.
- The `StringIndexer` utility assigns numerical matrices to string-based global destinations.
- The ALS algorithm calculates latent feature vectors for both the generalized user paths and the destination ratings matrix.
- Key hyperparameters include `rank=15`, `maxIter=10`, and a regularization parameter (`regParam=0.1`) to prevent operational overfitting.
- The system operates restrictively: taking the active target user profile and computing dot products against the transformed rating vectors of *only* the locations that survived the Content-Based Filtering step.

## Evaluation
The mathematical accuracy of the ALS Collaborative Filtering model is evaluated using the **Root Mean Square Error (RMSE)** metric via PySpark's `RegressionEvaluator`.
The synthetically established interactions matrix is split into an 80/20 train/test distribution framework. The RMSE score validates the average variance between the ALS model's predicted traveler ratings and the historically "known" rating values.

## Results
The executed hybrid PySpark pipeline successfully yields hyper-personalized results that rigidly adhere to hard criteria (such as a $300 maximum daily budget and specific seasonal requirements) while discovering latent preference connections via ALS. 
The implementation returns precisely ordered, mathematically validated top-15 recommendation sets seamlessly within the Databricks distributed execution environment in a matter of seconds.

## Limitations
- **Cold Start Problem:** New travelers without existing rating interactions have inherently unrefined baseline rating assumptions in the early stages before the ALS vectors adapt.
- **Synthetic Interactions:** Due to the absence of genuine real-world user engagement data in the core dataset, the matrix utilizes algorithmically generated rating clusters, which simulates scale but limits realistic historical pattern recognition.
- **Hardware Profile Restrictions:** While processing scales horizontally in PySpark, extreme expansions of the destination dataset (e.g., millions of locations) will require heavier tier cluster provisioning on the Databricks platform.

## Future Work
Subsequent refinements of this architecture will involve:
1. Sourcing and ingesting authentic historical traveler databases to replace the synthetic interaction generation layer.
2. Deploying a dedicated REST API using FastAPI or Flask to completely decouple the PySpark processing pipeline from a modern client-side frontend.
3. Introducing hyperparameter tuning via Spark `CrossValidator` and expanding the Content-Based layer to support weighted geographical proximity scoring.
