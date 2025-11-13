import React, { useEffect, useRef, useState } from 'react';

const ZeldaClone = () => {
  const canvasRef = useRef(null);
  const [player, setPlayer] = useState({ x: 50, y: 50 });
  const [direction, setDirection] = useState('right');
  const [enemies, setEnemies] = useState([{ x: 200, y: 200 }, { x: 300, y: 300 }]);
  const [collectibles, setCollectibles] = useState([{ x: 100, y: 100 }, { x: 400, y: 400 }]);
  const [score, setScore] = useState(0);
  const [highScore, setHighScore] = useState(0);
  const [health, setHealth] = useState(100);
  const [qTable, setQTable] = useState({});
  const [epsilon, setEpsilon] = useState(1.0);
  const [alpha, setAlpha] = useState(0.1);
  const [gamma, setGamma] = useState(0.9);
  const [time, setTime] = useState(0);

  const walls = [
    { x: 0, y: 0, width: 500, height: 10 }, // Top wall
    { x: 0, y: 0, width: 10, height: 500 }, // Left wall
    { x: 490, y: 0, width: 10, height: 500 }, // Right wall
    { x: 0, y: 490, width: 500, height: 10 }, // Bottom wall
    { x: 100, y: 100, width: 100, height: 10 }, // Interior wall 1
    { x: 300, y: 300, width: 10, height: 100 }, // Interior wall 2
  ];

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');
    let frameCount = 0;
    let animationFrameId;

    const render = () => {
      frameCount++;
      context.clearRect(0, 0, canvas.width, canvas.height);

      // Draw background
      context.fillStyle = '#1E1E1E'; // Dark gray background
      context.fillRect(0, 0, canvas.width, canvas.height);

      // Draw player
      context.fillStyle = '#00FF00'; // Bright green
      context.beginPath();
      context.arc(player.x + 10, player.y + 10, 10, 0, Math.PI * 2);
      context.fill();
      context.closePath();

      // Draw direction indicator
      context.fillStyle = '#FFFFFF'; // White
      context.beginPath();
      switch (direction) {
        case 'right':
          context.moveTo(player.x + 20, player.y + 10);
          context.lineTo(player.x + 30, player.y + 10);
          break;
        case 'down':
          context.moveTo(player.x + 10, player.y + 20);
          context.lineTo(player.x + 10, player.y + 30);
          break;
        case 'left':
          context.moveTo(player.x, player.y + 10);
          context.lineTo(player.x - 10, player.y + 10);
          break;
        case 'up':
          context.moveTo(player.x + 10, player.y);
          context.lineTo(player.x + 10, player.y - 10);
          break;
        default:
          break;
      }
      context.stroke();
      context.closePath();

      // Draw enemies
      context.fillStyle = '#FF0000'; // Bright red
      enemies.forEach((enemy) => {
        context.fillRect(enemy.x, enemy.y, 20, 20);
      });

      // Draw collectibles
      context.fillStyle = '#FFFF00'; // Bright yellow
      collectibles.forEach((collectible) => {
        context.fillRect(collectible.x, collectible.y, 10, 10);
      });

      // Draw walls
      context.fillStyle = '#888888'; // Gray
      walls.forEach((wall) => {
        context.fillRect(wall.x, wall.y, wall.width, wall.height);
      });

      // Draw score, health, and high score
      context.fillStyle = '#FFFFFF'; // White
      context.font = '20px Arial';
      context.fillText(`Score: ${score}`, 10, 20);
      context.fillText(`Health: ${health}`, 10, 40);
      context.fillText(`High Score: ${highScore}`, 10, 60);
      context.fillText(`Time: ${time}`, 10, 80);

      // Auto-play logic
      if (frameCount % 30 === 0) {
        movePlayer();
        moveEnemies();
        checkCollisions();
        setTime((prevTime) => prevTime + 1);
      }

      animationFrameId = window.requestAnimationFrame(render);
    };

    const movePlayer = () => {
      const state = `${player.x},${player.y}`;
      const actions = ['right', 'down', 'left', 'up'];
      let action;

      if (Math.random() < epsilon) {
        // Explore: choose a random action
        action = actions[Math.floor(Math.random() * actions.length)];
      } else {
        // Exploit: choose the best action based on Q-table
        const qValues = actions.map((a) => qTable[`${state},${a}`] || 0);
        const maxQValue = Math.max(...qValues);
        const bestActions = actions.filter((a) => qTable[`${state},${a}`] === maxQValue);
        action = bestActions[Math.floor(Math.random() * bestActions.length)];
      }

      setDirection(action);
      switch (action) {
        case 'right':
          setPlayer((prev) => ({ x: Math.min(prev.x + 10, canvas.width - 20), y: prev.y }));
          break;
        case 'down':
          setPlayer((prev) => ({ x: prev.x, y: Math.min(prev.y + 10, canvas.height - 20) }));
          break;
        case 'left':
          setPlayer((prev) => ({ x: Math.max(prev.x - 10, 0), y: prev.y }));
          break;
        case 'up':
          setPlayer((prev) => ({ x: prev.x, y: Math.max(prev.y - 10, 0) }));
          break;
        default:
          break;
      }

      const newState = `${player.x},${player.y}`;
      const reward = checkCollisions() ? -10 : 10;
      const oldQValue = qTable[`${state},${action}`] || 0;
      const nextMax = Math.max(...actions.map((a) => qTable[`${newState},${a}`] || 0));
      const newQValue = oldQValue + alpha * (reward + gamma * nextMax - oldQValue);
      setQTable((prev) => ({ ...prev, [`${state},${action}`]: newQValue }));

      setEpsilon(Math.max(epsilon * 0.99, 0.1));
    };

    const moveEnemies = () => {
      setEnemies((prevEnemies) =>
        prevEnemies.map((enemy) => {
          const newEnemy = { ...enemy };
          const dx = player.x - enemy.x;
          const dy = player.y - enemy.y;
          if (Math.abs(dx) > Math.abs(dy)) {
            if (dx > 0) {
              newEnemy.x = Math.min(newEnemy.x + 10, canvas.width - 20);
            } else {
              newEnemy.x = Math.max(newEnemy.x - 10, 0);
            }
          } else {
            if (dy > 0) {
              newEnemy.y = Math.min(newEnemy.y + 10, canvas.height - 20);
            } else {
              newEnemy.y = Math.max(newEnemy.y - 10, 0);
            }
          }

          // Check for collisions with walls
          walls.forEach((wall) => {
            if (
              newEnemy.x < wall.x + wall.width &&
              newEnemy.x + 20 > wall.x &&
              newEnemy.y < wall.y + wall.height &&
              newEnemy.y + 20 > wall.y
            ) {
              // Revert enemy position if colliding with a wall
              if (dx > 0) {
                newEnemy.x = Math.max(newEnemy.x - 10, 0);
              } else {
                newEnemy.x = Math.min(newEnemy.x + 10, canvas.width - 20);
              }
              if (dy > 0) {
                newEnemy.y = Math.max(newEnemy.y - 10, 0);
              } else {
                newEnemy.y = Math.min(newEnemy.y + 10, canvas.height - 20);
              }
            }
          });

          return newEnemy;
        })
      );
    };

    const checkCollisions = () => {
      let collision = false;
      enemies.forEach((enemy) => {
        if (
          player.x < enemy.x + 20 &&
          player.x + 20 > enemy.x &&
          player.y < enemy.y + 20 &&
          player.y + 20 > enemy.y
        ) {
          setHealth((prevHealth) => Math.max(prevHealth - 10, 0));
          setScore((prevScore) => Math.max(prevScore - 50, 0)); // Penalize score for colliding with enemies
          collision = true;
        }
      });

      setCollectibles((prevCollectibles) =>
        prevCollectibles.filter((collectible) => {
          if (
            player.x < collectible.x + 10 &&
            player.x + 20 > collectible.x &&
            player.y < collectible.y + 10 &&
            player.y + 20 > collectible.y
          ) {
            setScore((prevScore) => prevScore + 100); // Reward score for collecting collectibles
            return false;
          }
          return true;
        })
      );

      walls.forEach((wall) => {
        if (
          player.x < wall.x + wall.width &&
          player.x + 20 > wall.x &&
          player.y < wall.y + wall.height &&
          player.y + 20 > wall.y
        ) {
          // Revert player position if colliding with a wall
          switch (direction) {
            case 'right':
              setPlayer((prev) => ({ x: prev.x - 10, y: prev.y }));
              break;
            case 'down':
              setPlayer((prev) => ({ x: prev.x, y: prev.y - 10 }));
              break;
            case 'left':
              setPlayer((prev) => ({ x: prev.x + 10, y: prev.y }));
              break;
            case 'up':
              setPlayer((prev) => ({ x: prev.x, y: prev.y + 10 }));
              break;
            default:
              break;
          }
        }
      });

      if (health <= 0 || collectibles.length === 0) {
        if (score > highScore) {
          setHighScore(score);
        }
        resetGame();
      }

      return collision;
    };

    const resetGame = () => {
      setPlayer({ x: 50, y: 50 });
      setDirection('right');
      setEnemies([{ x: 200, y: 200 }, { x: 300, y: 300 }]);
      setCollectibles([{ x: 100, y: 100 }, { x: 400, y: 400 }]);
      setScore(0);
      setHealth(100);
      setQTable({});
      setEpsilon(1.0);
      setTime(0);
    };

    render();

    return () => {
      window.cancelAnimationFrame(animationFrameId);
    };
  }, [player, direction, enemies, collectibles, score, health, qTable, epsilon, alpha, gamma, time, highScore]);

  return <canvas ref={canvasRef} width={500} height={500} className="border border-black" />;
};

export default ZeldaClone;
