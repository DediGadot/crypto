"""
Deep Q-Network (DQN) Strategy for Crypto Trading

This strategy uses Deep Q-Network reinforcement learning to make trading decisions.
DQN learns an optimal policy by maximizing cumulative rewards through interaction
with the trading environment, making it adaptive to changing market conditions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta
from collections import deque
import random

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None

from ..strategies import BaseStrategy, Signal
from ..ml_features import FeatureEngineer
from ..ml_models import ModelManager

logger = logging.getLogger(__name__)


class TradingEnvironment:
    """
    Trading environment for DQN agent.
    
    Simulates a trading environment where the agent can take actions
    and receive rewards based on the market performance.
    """
    
    def __init__(self, df: pd.DataFrame, features: pd.DataFrame, 
                 initial_balance: float = 10000.0, transaction_cost: float = 0.001):
        """
        Initialize trading environment.
        
        Args:
            df: OHLCV DataFrame
            features: Engineered features DataFrame
            initial_balance: Initial trading balance
            transaction_cost: Transaction cost per trade
        """
        self.df = df.copy()
        self.features = features.copy()
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        
        # Remove NaN values
        valid_idx = ~(self.features.isna().any(axis=1))
        self.df = self.df[valid_idx]
        self.features = self.features[valid_idx]
        
        if len(self.df) == 0:
            raise ValueError("No valid data after removing NaN values")
        
        # Environment state
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0  # 0: no position, 1: long, -1: short
        self.position_size = 0.0
        self.entry_price = 0.0
        self.total_trades = 0
        self.profitable_trades = 0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """Get current environment state."""
        if self.current_step >= len(self.features):
            return np.zeros(len(self.features.columns) + 4)  # Features + position info
        
        # Market features
        market_state = self.features.iloc[self.current_step].values
        
        # Position information
        position_info = np.array([
            self.position,  # Current position
            self.position_size / self.initial_balance,  # Normalized position size
            self.balance / self.initial_balance,  # Normalized balance
            self.total_trades / 100.0  # Normalized trade count
        ])
        
        return np.concatenate([market_state, position_info])
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take an action in the environment.
        
        Args:
            action: Action to take (0: hold, 1: buy, 2: sell)
        
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        if self.current_step >= len(self.df) - 1:
            return self._get_state(), 0.0, True, {}
        
        current_price = self.df.iloc[self.current_step]['close']
        next_price = self.df.iloc[self.current_step + 1]['close']
        
        reward = 0.0
        trade_made = False
        
        # Execute action
        if action == 1:  # Buy
            if self.position <= 0:  # Can buy if no position or short
                if self.position == -1:  # Close short position
                    profit = (self.entry_price - current_price) * self.position_size
                    reward += profit / self.initial_balance
                    self.balance += profit - (self.transaction_cost * self.position_size)
                    trade_made = True
                    self.total_trades += 1
                    if profit > 0:
                        self.profitable_trades += 1
                
                # Open long position
                self.position = 1
                self.position_size = self.balance * 0.95  # Use 95% of balance
                self.entry_price = current_price
                self.balance -= self.transaction_cost * self.position_size
                
        elif action == 2:  # Sell
            if self.position >= 0:  # Can sell if no position or long
                if self.position == 1:  # Close long position
                    profit = (current_price - self.entry_price) * self.position_size / self.entry_price
                    profit_amount = profit * self.position_size
                    reward += profit
                    self.balance += profit_amount - (self.transaction_cost * self.position_size)
                    trade_made = True
                    self.total_trades += 1
                    if profit_amount > 0:
                        self.profitable_trades += 1
                
                # Open short position
                self.position = -1
                self.position_size = self.balance * 0.95
                self.entry_price = current_price
                self.balance -= self.transaction_cost * self.position_size
        
        # Calculate unrealized P&L for current position
        if self.position == 1:  # Long position
            unrealized_pnl = (next_price - self.entry_price) / self.entry_price
            reward += unrealized_pnl * 0.1  # Small reward for unrealized gains
        elif self.position == -1:  # Short position
            unrealized_pnl = (self.entry_price - next_price) / self.entry_price
            reward += unrealized_pnl * 0.1
        
        # Penalty for excessive trading
        if trade_made:
            reward -= 0.01  # Small penalty for each trade
        
        # Move to next step
        self.current_step += 1
        next_state = self._get_state()
        done = self.current_step >= len(self.df) - 1
        
        info = {
            'balance': self.balance,
            'position': self.position,
            'total_trades': self.total_trades,
            'profitable_trades': self.profitable_trades,
            'win_rate': self.profitable_trades / max(self.total_trades, 1)
        }
        
        return next_state, reward, done, info


class DQNAgent:
    """
    Deep Q-Network agent for trading.
    """
    
    def __init__(self, state_size: int, action_size: int = 3, 
                 learning_rate: float = 0.001, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995, memory_size: int = 2000,
                 batch_size: int = 32, hidden_layers: List[int] = [64, 64]):
        """
        Initialize DQN agent.
        
        Args:
            state_size: Size of state space
            action_size: Size of action space (3: hold, buy, sell)
            learning_rate: Learning rate for neural network
            gamma: Discount factor for future rewards
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            memory_size: Size of experience replay buffer
            batch_size: Training batch size
            hidden_layers: List of hidden layer sizes
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # Experience replay
        self.memory = deque(maxlen=memory_size)
        
        # Neural networks
        self.q_network = self._build_model(hidden_layers)
        self.target_network = self._build_model(hidden_layers)
        self._update_target_network()
    
    def _build_model(self, hidden_layers: List[int]) -> tf.keras.Model:
        """Build neural network model."""
        model = Sequential()
        
        # Input layer
        model.add(Dense(hidden_layers[0], input_dim=self.state_size, activation='relu'))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            model.add(Dense(units, activation='relu'))
            model.add(BatchNormalization())
            model.add(Dropout(0.2))
        
        # Output layer
        model.add(Dense(self.action_size, activation='linear'))
        
        model.compile(optimizer=Adam(learning_rate=self.learning_rate), loss='mse')
        return model
    
    def _update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.set_weights(self.q_network.get_weights())
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 next_state: np.ndarray, done: bool):
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray) -> int:
        """Choose action using epsilon-greedy policy."""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self):
        """Train the model on a batch of experiences."""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = np.array([experience[0] for experience in batch])
        actions = np.array([experience[1] for experience in batch])
        rewards = np.array([experience[2] for experience in batch])
        next_states = np.array([experience[3] for experience in batch])
        dones = np.array([experience[4] for experience in batch])
        
        # Predict Q-values for current states
        q_values = self.q_network.predict(states, verbose=0)
        
        # Predict Q-values for next states using target network
        next_q_values = self.target_network.predict(next_states, verbose=0)
        
        # Update Q-values
        for i in range(self.batch_size):
            if dones[i]:
                q_values[i][actions[i]] = rewards[i]
            else:
                q_values[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Train the model
        self.q_network.fit(states, q_values, epochs=1, verbose=0)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class DQNStrategy(BaseStrategy):
    """
    Deep Q-Network-based trading strategy.
    
    Uses reinforcement learning to learn optimal trading policies
    through interaction with a trading environment.
    """
    
    def __init__(self,
                 episodes: int = 1000,
                 learning_rate: float = 0.001,
                 gamma: float = 0.95,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 memory_size: int = 2000,
                 batch_size: int = 32,
                 hidden_layers: List[int] = [64, 64],
                 target_update_frequency: int = 100,
                 train_window: int = 1000,
                 retrain_frequency: int = 30,
                 confidence_threshold: float = 0.6,
                 models_dir: str = "models/dqn"):
        """
        Initialize DQN Strategy.
        
        Args:
            episodes: Number of training episodes
            learning_rate: Learning rate for neural network
            gamma: Discount factor for future rewards
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            memory_size: Size of experience replay buffer
            batch_size: Training batch size
            hidden_layers: List of hidden layer sizes
            target_update_frequency: Frequency of target network updates
            train_window: Number of historical periods for training
            retrain_frequency: Frequency of model retraining (in days)
            confidence_threshold: Minimum confidence for signal generation
            models_dir: Directory to save models
        """
        super().__init__("Deep Q-Network Strategy")
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available. Install with: pip install tensorflow")
        
        # DQN parameters
        self.episodes = episodes
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.hidden_layers = hidden_layers
        self.target_update_frequency = target_update_frequency
        
        # Strategy parameters
        self.train_window = train_window
        self.retrain_frequency = retrain_frequency
        self.confidence_threshold = confidence_threshold
        
        # Initialize components
        self.feature_engineer = FeatureEngineer(
            lookback_periods=[5, 10, 20],
            target_periods=[1],
            scale_features=True,
            scaler_type='minmax'
        )
        
        self.model_manager = ModelManager(models_dir)
        
        # Model state
        self.agent = None
        self.last_training_date = None
        self.feature_names = []
        self.training_history = []
        self.state_size = None
        
        logger.info(f"Initialized {self.name} with {episodes} episodes")
    
    def _train_agent(self, df: pd.DataFrame) -> DQNAgent:
        """
        Train DQN agent on trading environment.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Trained DQN agent
        """
        logger.info("Training DQN agent...")
        
        # Engineer features
        features_df, _ = self.feature_engineer.engineer_features(
            df, create_targets=False
        )
        
        # Fit and transform features
        self.feature_engineer.fit_scaler(features_df)
        features_scaled = self.feature_engineer.transform_features(features_df)
        
        # Store feature information
        self.feature_names = features_df.columns.tolist()
        self.state_size = len(features_df.columns) + 4  # Features + position info
        
        # Create trading environment
        env = TradingEnvironment(df, features_scaled)
        
        # Create DQN agent
        agent = DQNAgent(
            state_size=self.state_size,
            learning_rate=self.learning_rate,
            gamma=self.gamma,
            epsilon=self.epsilon,
            epsilon_min=self.epsilon_min,
            epsilon_decay=self.epsilon_decay,
            memory_size=self.memory_size,
            batch_size=self.batch_size,
            hidden_layers=self.hidden_layers
        )
        
        # Training loop
        episode_rewards = []
        episode_trades = []
        
        for episode in range(self.episodes):
            state = env.reset()
            total_reward = 0
            
            while True:
                # Choose and take action
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                
                # Store experience
                agent.remember(state, action, reward, next_state, done)
                
                total_reward += reward
                state = next_state
                
                if done:
                    break
            
            # Train agent
            agent.replay()
            
            # Update target network
            if episode % self.target_update_frequency == 0:
                agent._update_target_network()
            
            episode_rewards.append(total_reward)
            episode_trades.append(info['total_trades'])
            
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_trades = np.mean(episode_trades[-100:])
                logger.info(f"Episode {episode}, Avg Reward: {avg_reward:.4f}, Avg Trades: {avg_trades:.1f}, Epsilon: {agent.epsilon:.3f}")
        
        # Calculate final performance metrics
        final_metrics = {
            'avg_reward': float(np.mean(episode_rewards[-100:])),
            'total_episodes': self.episodes,
            'final_epsilon': agent.epsilon,
            'avg_trades_per_episode': float(np.mean(episode_trades)),
            'training_samples': len(df)
        }
        
        logger.info(f"DQN training completed. Average reward: {final_metrics['avg_reward']:.4f}")
        
        # Save model
        model_id = self.model_manager.save_model(
            model=agent,
            model_name=f"dqn_{datetime.now().strftime('%Y%m%d')}",
            model_type="dqn",
            performance_metrics=final_metrics,
            feature_names=self.feature_names,
            hyperparameters={
                'episodes': self.episodes,
                'learning_rate': self.learning_rate,
                'gamma': self.gamma,
                'epsilon_min': self.epsilon_min,
                'epsilon_decay': self.epsilon_decay,
                'memory_size': self.memory_size,
                'batch_size': self.batch_size,
                'hidden_layers': self.hidden_layers
            },
            additional_info={
                'train_window': self.train_window,
                'state_size': self.state_size
            }
        )
        
        # Store training history
        self.training_history.append({
            'timestamp': datetime.now(),
            'model_id': model_id,
            'episodes': self.episodes,
            'avg_reward': final_metrics['avg_reward'],
            'final_epsilon': final_metrics['final_epsilon']
        })
        
        logger.info(f"DQN agent trained and saved with ID: {model_id}")
        return agent
    
    def _should_retrain(self, current_date: datetime) -> bool:
        """Check if model should be retrained."""
        if self.agent is None or self.last_training_date is None:
            return True
        
        days_since_training = (current_date - self.last_training_date).days
        return days_since_training >= self.retrain_frequency
    
    def _load_best_agent(self) -> Optional[DQNAgent]:
        """Load the best available agent."""
        best_model_id = self.model_manager.get_best_model('dqn', 'avg_reward')
        
        if best_model_id:
            agent, metadata = self.model_manager.load_model(best_model_id)
            self.feature_names = metadata.get('feature_names', [])
            self.state_size = metadata.get('additional_info', {}).get('state_size', 0)
            logger.info(f"Loaded best agent: {best_model_id}")
            return agent
        
        return None
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals using DQN agent.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Series with trading signals
        """
        logger.info(f"Generating signals for {self.name}")
        
        if len(df) < self.train_window:
            logger.warning(f"Insufficient data for training: {len(df)} < {self.train_window}")
            return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Check if we need to retrain
        current_date = df.index[-1] if hasattr(df.index, 'to_pydatetime') else datetime.now()
        
        if self._should_retrain(current_date):
            try:
                # Prepare training data
                train_df = df.iloc[-self.train_window:].copy()
                self.agent = self._train_agent(train_df)
                self.last_training_date = current_date
                
            except Exception as e:
                logger.error(f"Error training agent: {e}")
                # Try to load existing agent
                self.agent = self._load_best_agent()
                if self.agent is None:
                    logger.error("No agent available for prediction")
                    return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Load agent if not available
        if self.agent is None:
            self.agent = self._load_best_agent()
            if self.agent is None:
                logger.error("No agent available for prediction")
                return pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Generate predictions
        try:
            # Engineer features for entire dataset
            features_df, _ = self.feature_engineer.engineer_features(
                df, create_targets=False
            )
            features_scaled = self.feature_engineer.transform_features(features_df)
            
            # Create environment for inference
            env = TradingEnvironment(df, features_scaled)
            
            # Generate signals
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
            
            # Set agent to exploitation mode (no exploration)
            original_epsilon = self.agent.epsilon
            self.agent.epsilon = 0.0
            
            state = env.reset()
            step = 0
            
            while step < len(df) - 1:
                # Get action from agent
                action = self.agent.act(state)
                
                # Map action to signal
                signal_map = {0: Signal.HOLD.value, 1: Signal.BUY.value, 2: Signal.SELL.value}
                signals.iloc[step] = signal_map.get(action, Signal.HOLD.value)
                
                # Take step in environment
                state, _, done, _ = env.step(action)
                step += 1
                
                if done:
                    break
            
            # Restore original epsilon
            self.agent.epsilon = original_epsilon
            
            logger.info(f"Generated {(signals == Signal.BUY.value).sum()} buy signals and "
                       f"{(signals == Signal.SELL.value).sum()} sell signals")
        
        except Exception as e:
            logger.error(f"Error generating predictions: {e}")
            signals = pd.Series(Signal.HOLD.value, index=df.index, name='signal')
        
        # Store signals and calculate positions
        self.signals = signals
        self.positions = self.calculate_positions(signals)
        
        return signals
    
    def get_model_stats(self) -> Dict:
        """Get model-specific statistics."""
        base_stats = self.get_strategy_stats()
        
        model_stats = {
            'model_type': 'Deep Q-Network',
            'episodes': self.episodes,
            'learning_rate': self.learning_rate,
            'gamma': self.gamma,
            'epsilon_min': self.epsilon_min,
            'hidden_layers': self.hidden_layers,
            'train_window': self.train_window,
            'retrain_frequency': self.retrain_frequency,
            'last_training_date': self.last_training_date,
            'training_history_count': len(self.training_history),
            'state_size': self.state_size
        }
        
        # Add latest training metrics
        if self.training_history:
            latest_training = self.training_history[-1]
            model_stats['latest_training'] = {
                'avg_reward': latest_training['avg_reward'],
                'final_epsilon': latest_training['final_epsilon'],
                'episodes': latest_training['episodes']
            }
        
        base_stats.update(model_stats)
        return base_stats
    
    def predict_next_day(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict next day's signal.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Dictionary with prediction details
        """
        if self.agent is None:
            self.agent = self._load_best_agent()
            if self.agent is None:
                return {
                    'signal': Signal.HOLD.value,
                    'confidence': 0.0,
                    'q_values': None,
                    'error': 'No agent available'
                }
        
        try:
            # Engineer features
            features_df, _ = self.feature_engineer.engineer_features(df, create_targets=False)
            features_scaled = self.feature_engineer.transform_features(features_df)
            
            # Create environment and get current state
            env = TradingEnvironment(df, features_scaled)
            state = env.reset()
            
            # Get Q-values for current state
            q_values = self.agent.q_network.predict(state.reshape(1, -1), verbose=0)[0]
            
            # Get action
            action = np.argmax(q_values)
            
            # Map action to signal
            signal_map = {0: Signal.HOLD.value, 1: Signal.BUY.value, 2: Signal.SELL.value}
            signal = signal_map.get(action, Signal.HOLD.value)
            
            # Calculate confidence as max Q-value
            confidence = float(np.max(q_values))
            
            return {
                'signal': signal,
                'confidence': confidence,
                'q_values': {
                    'hold': float(q_values[0]),
                    'buy': float(q_values[1]),
                    'sell': float(q_values[2])
                },
                'action': int(action),
                'timestamp': df.index[-1]
            }
            
        except Exception as e:
            logger.error(f"Error in next day prediction: {e}")
            return {
                'signal': Signal.HOLD.value,
                'confidence': 0.0,
                'q_values': None,
                'error': str(e)
            }