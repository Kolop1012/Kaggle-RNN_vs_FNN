Description
Evaluation

The evaluation metric for this competition is Root Mean Squared Logarithmic Error.

The RMSLE is calculated as:
where:

    is the total number of instances,
    is the predicted value of the target for instance (i),
    is the actual value of the target for instance (i), and,
    is the natural logarithm.

Submission File

For each id in the test set, you must predict a value for the sales variable. The file should contain a header and have the following format:

id,sales
3000888,0.0
3000889,0.0
3000890,0.0
3000891,0.0
3000892,0.0
etc.

Frequently Asked Questions
What is a Getting Started competition?

Getting Started competitions were created by Kaggle data scientists for people who have little to no machine learning background. They are a great place to begin if you are new to data science or just finished a MOOC and want to get involved in Kaggle.

Getting Started competitions are a non-competitive way to get familiar with Kaggle’s platform, learn basic machine learning concepts, and start meeting people in the community. They have no cash prize and are on a rolling timeline.
What’s the difference between a private and public leaderboard?

In this competition, because it is a Getting Started competition, there is no difference. We're scoring the entire test set on the Public Leaderboard. And we will refresh the competition every three months, so the Private Leaderboard is irrelevant.

For non-Getting Started Kaggle competitions, there is the concept of a public and private leaderboard to prevent participants from “overfitting” to the leaderboard. If your model is “overfit” to a dataset then it is not generalizable outside of the dataset you trained it on. This means that your model would have low accuracy on another sample of data taken from a similar dataset.
How do I create and manage a team?

When you accept the competition rules, a team will be created for you. You can invite others to your team, accept a merger with another team, and update basic information like team name by going to the Team page.

We've heard from many Kagglers that teaming up is the best way to learn new skills AND have fun. If you don't have a teammate already, consider asking if anyone wants to team up in the discussion forum.
What are Notebooks?

Kaggle Notebooks is a cloud computational environment that enables reproducible and collaborative analysis. Kernels supports scripts in R and Python, Jupyter Notebooks, and RMarkdown reports. Go to the Notebooks tab to view all of the publicly shared code on this competition. For more on how to use Notebooks to learn data science, visit Kaggle's Learn Courses.
How do I make a submission?

In this code competition, your submission.csv file must be generated as an output from a Kaggle notebook. To submit from a notebook, you should:

    "Commit" / "Save & Run" a notebook that generates a submission.csv containing your predictions in the correct format (requirements described above).
    Go to the "Output" section of the notebook in viewer mode.
    The submission.csv can then be submitted to the competition via the "Submit to Competition" button.

This is not a code competition with a hidden test set. And there is no private leaderboard. Therefore, your code will not be re-run on a private test set, and the test set provided on the Data page is the full set of observations for which your submission.csv must make predictions.
Why did my team disappear from the leaderboard?

To keep with the spirit of getting-started competitions, we have implemented a three month rolling window on submissions. Once a submission is more than three months old, it will be invalidated and no longer count towards the leaderboard.

If your team has no submissions in the previous three months, the team will also drop from the leaderboard. This will keep the leaderboard at a manageable size, freshen it up, and prevent newcomers from getting lost in a sea of abandoned scores.

"I worked so hard to get that score! Give it back!" Read more about our decision to implement rolling leaderboards, covered in the Titanic Getting Started Competition forum here.
How do I contact Support?

Kaggle does not have a dedicated support team so you’ll typically find that you receive a response more quickly by asking your question in the appropriate forum. (For this competition, you’ll want to use this competition's discussion forum.

Support is only able to help with issues that are being experienced by all participants. Before contacting support, please check the discussion forum for information on your problem. If you can’t find it, you can post your problem in the forum so a fellow participant or a Kaggle team member can provide help. The forums are full of useful information on the data, metric, and different approaches. We encourage you to use the forums often. If you share your knowledge, you'll find that others will share a lot in turn!

If your problem persists or it seems to be effective all participants then please contact us.
Citation

Alexis Cook, DanB, inversion, and Ryan Holbrook. Store Sales - Time Series Forecasting. https://www.kaggle.com/competitions/store-sales-time-series-forecasting, 2021. Kaggle.