def create_signal(prices_pre, window=12, top_n=20):
    df = prices_pre.copy()

    # 1. rolling 12M average return
    df['average_return_1y'] = (
        df.groupby(level='Ticker')['monthly_past_return']
          .transform(lambda x: x.rolling(window).mean())
    )

    # 2. rank within each month
    df['rank'] = (
        df.groupby(level='Date')['average_return_1y']
          .rank(ascending=False, method='first')
    )

    # 3. signal
    df['signal'] = df['rank'] <= top_n

    return df
