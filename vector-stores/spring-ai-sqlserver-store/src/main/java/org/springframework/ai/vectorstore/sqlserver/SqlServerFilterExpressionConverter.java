/*
 * Copyright 2023-2024 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.vectorstore.sqlserver;

import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.Filter.Expression;
import org.springframework.ai.vectorstore.filter.Filter.Group;
import org.springframework.ai.vectorstore.filter.Filter.Key;
import org.springframework.ai.vectorstore.filter.Filter.Value;
import org.springframework.ai.vectorstore.filter.converter.AbstractFilterExpressionConverter;

import java.util.List;

/**
 * Converts {@link Filter.Expression} into SQL Server WHERE clause format.
 * Uses SQL Server's JSON_VALUE function to query JSON metadata fields.
 *
 * <p>Supported expression types:
 * <ul>
 *   <li>Comparison operators: EQ, NE, GT, GTE, LT, LTE</li>
 *   <li>Logical operators: AND, OR, NOT</li>
 *   <li>Inclusion operators: IN, NIN</li>
 *   <li>Null checks: ISNULL, ISNOTNULL</li>
 * </ul>
 *
 * <p>Example usage:
 * <pre>{@code
 * // country == 'KR' AND year >= 2020
 * // Converts to: JSON_VALUE(metadata, '$.country') = 'KR' AND CAST(JSON_VALUE(metadata, '$.year') AS INT) >= 2020
 * }</pre>
 *
 * @author HyeonJun Choi
 * @since 1.0.0
 * @see <a href="https://learn.microsoft.com/sql/t-sql/functions/json-value-transact-sql">SQL Server JSON_VALUE</a>
 * @see <a href="https://learn.microsoft.com/sql/t-sql/data-types/vector-data-type">SQL Server Vector Data Type</a>
 */
public class SqlServerFilterExpressionConverter extends AbstractFilterExpressionConverter {

	private static final String DEFAULT_METADATA_COLUMN = "metadata";

	private final String metadataColumn;

	/**
	 * Creates a converter with the default metadata column name ('metadata').
	 */
	public SqlServerFilterExpressionConverter() {
		this(DEFAULT_METADATA_COLUMN);
	}

	/**
	 * Creates a converter with the specified metadata column name.
	 *
	 * @param metadataColumn the name of the JSON column containing metadata
	 */
	public SqlServerFilterExpressionConverter(String metadataColumn) {
		this.metadataColumn = metadataColumn;
	}

	@Override
	protected void doExpression(Expression ex, StringBuilder context) {
		switch (ex.type()) {
			case AND -> {
				// 좌측 표현식 변환
				this.convertOperand(ex.left(), context);
				context.append(" AND ");
				// 우측 표현식 변환
				this.convertOperand(ex.right(), context);
			}
			case OR -> {
				// 좌측 표현식 변환
				this.convertOperand(ex.left(), context);
				context.append(" OR ");
				// 우측 표현식 변환
				this.convertOperand(ex.right(), context);
			}
			case EQ -> handleComparisonExpression(ex, "=", context);
			case NE -> handleComparisonExpression(ex, "<>", context);
			case GT -> handleComparisonExpression(ex, ">", context);
			case GTE -> handleComparisonExpression(ex, ">=", context);
			case LT -> handleComparisonExpression(ex, "<", context);
			case LTE -> handleComparisonExpression(ex, "<=", context);
			case IN -> handleInExpression(ex, context, false);
			case NIN -> handleInExpression(ex, context, true);
			case ISNULL -> handleNullExpression(ex, context, true);
			case ISNOTNULL -> handleNullExpression(ex, context, false);
			default -> throw new UnsupportedOperationException(
					"지원하지 않는 표현식 타입입니다: " + ex.type());
		}
	}

	/**
	 * Handles comparison expressions (EQ, NE, GT, GTE, LT, LTE).
	 * Applies CAST for numeric types to ensure proper type conversion.
	 */
	private void handleComparisonExpression(Expression expression, String operator, StringBuilder context) {
		Value valueOperand = (Value) expression.right();
		Object value = valueOperand.value();

		// 숫자 타입인 경우 CAST 적용
		if (isNumericValue(value)) {
			context.append("CAST(");
			this.convertOperand(expression.left(), context);
			context.append(" AS ");
			context.append(getSqlNumericType(value));
			context.append(")");
		}
		else {
			this.convertOperand(expression.left(), context);
		}

		context.append(" ").append(operator).append(" ");
		this.convertOperand(expression.right(), context);
	}

	/**
	 * Handles IN/NIN expressions using SQL Server's IN operator.
	 */
	private void handleInExpression(Expression expression, StringBuilder context, boolean isNegated) {
		if (isNegated) {
			context.append("NOT ");
		}

		this.convertOperand(expression.left(), context);
		context.append(" IN ");
		this.convertOperand(expression.right(), context);
	}

	/**
	 * Handles ISNULL/ISNOTNULL expressions.
	 */
	private void handleNullExpression(Expression expression, StringBuilder context, boolean isNull) {
		this.convertOperand(expression.left(), context);
		context.append(isNull ? " IS NULL" : " IS NOT NULL");
	}

	@Override
	protected void doKey(Key filterKey, StringBuilder context) {
		String key = filterKey.key();

		// Remove outer quotes if present
		if (hasOuterQuotes(key)) {
			key = removeOuterQuotes(key);
		}

		context.append("JSON_VALUE(")
				.append(this.metadataColumn)
				.append(", '$.")
				.append(key)
				.append("')");
	}

	@Override
	protected void doValue(Value filterValue, StringBuilder context) {
		Object value = filterValue.value();

		if (value instanceof List<?> list) {
			context.append("(");
			for (int i = 0; i < list.size(); i++) {
				appendSingleValue(list.get(i), context);
				if (i < list.size() - 1) {
					context.append(", ");
				}
			}
			context.append(")");
		}
		else {
			appendSingleValue(value, context);
		}
	}

	/**
	 * Converts a single value to SQL format.
	 * Strings are wrapped in single quotes with proper escaping to prevent SQL injection.
	 */
	private void appendSingleValue(Object value, StringBuilder context) {
		if (value instanceof String text) {
			String escapedText = text.replace("'", "''");
			context.append("'").append(escapedText).append("'");
		}
		else if (value instanceof Boolean boolValue) {
			context.append(boolValue ? "1" : "0");
		}
		else if (value == null) {
			context.append("NULL");
		}
		else {
			context.append(value);
		}
	}

	@Override
	protected void doStartGroup(Group group, StringBuilder context) {
		context.append("(");
	}

	@Override
	protected void doEndGroup(Group group, StringBuilder context) {
		context.append(")");
	}

	@Override
	protected void doStartValueRange(Value listValue, StringBuilder context) {
		context.append("(");
	}

	@Override
	protected void doEndValueRange(Value listValue, StringBuilder context) {
		context.append(")");
	}

	@Override
	protected void doAddValueRangeSpitter(Value listValue, StringBuilder context) {
		context.append(", ");
	}

	/**
	 * Checks if the value is a numeric type.
	 */
	private boolean isNumericValue(Object value) {
		return value instanceof Number;
	}

	/**
	 * Returns the SQL Server data type for numeric values.
	 */
	private String getSqlNumericType(Object value) {
		if (value instanceof Integer || value instanceof Long) {
			return "BIGINT";
		}
		else if (value instanceof Float || value instanceof Double) {
			return "FLOAT";
		}
		return "FLOAT";
	}

}
