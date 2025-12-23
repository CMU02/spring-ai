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

import java.util.List;

import org.junit.jupiter.api.Test;

import org.springframework.ai.vectorstore.filter.Filter.Expression;
import org.springframework.ai.vectorstore.filter.Filter.Group;
import org.springframework.ai.vectorstore.filter.Filter.Key;
import org.springframework.ai.vectorstore.filter.Filter.Value;
import org.springframework.ai.vectorstore.filter.FilterExpressionConverter;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.AND;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.EQ;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.GT;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.GTE;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.IN;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.ISNULL;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.ISNOTNULL;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.LT;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.LTE;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.NE;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.NIN;
import static org.springframework.ai.vectorstore.filter.Filter.ExpressionType.OR;

/**
 * Tests for {@link SqlServerFilterExpressionConverter}.
 * Validates the conversion of filter expressions to SQL Server WHERE clause format
 * using JSON_VALUE function for metadata filtering.
 *
 * @author HyeonJun Choi
 * @since 1.0.0
 */
public class SqlServerFilterExpressionConverterTests {

	private final FilterExpressionConverter converter = new SqlServerFilterExpressionConverter();

	@Test
	public void testEqualExpression() {
		// country == "KR"
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("country"), new Value("KR")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.country') = 'KR'");
	}

	@Test
	public void testNotEqualExpression() {
		// status != "deleted"
		String result = this.converter.convertExpression(
				new Expression(NE, new Key("status"), new Value("deleted")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.status') <> 'deleted'");
	}

	@Test
	public void testGreaterThanExpression() {
		// year > 2020
		String result = this.converter.convertExpression(
				new Expression(GT, new Key("year"), new Value(2020)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.year') AS BIGINT) > 2020");
	}

	@Test
	public void testGreaterThanOrEqualExpression() {
		// score >= 85.5
		String result = this.converter.convertExpression(
				new Expression(GTE, new Key("score"), new Value(85.5)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.score') AS FLOAT) >= 85.5");
	}

	@Test
	public void testLessThanExpression() {
		// priority < 10
		String result = this.converter.convertExpression(
				new Expression(LT, new Key("priority"), new Value(10)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.priority') AS BIGINT) < 10");
	}

	@Test
	public void testLessThanOrEqualExpression() {
		// temperature <= 36.5
		String result = this.converter.convertExpression(
				new Expression(LTE, new Key("temperature"), new Value(36.5)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.temperature') AS FLOAT) <= 36.5");
	}

	@Test
	public void testAndExpression() {
		// genre == "drama" AND year >= 2020
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Expression(EQ, new Key("genre"), new Value("drama")),
						new Expression(GTE, new Key("year"), new Value(2020))));

		assertThat(result).isEqualTo(
				"JSON_VALUE(metadata, '$.genre') = 'drama' AND CAST(JSON_VALUE(metadata, '$.year') AS BIGINT) >= 2020");
	}

	@Test
	public void testOrExpression() {
		// status == "active" OR status == "pending"
		String result = this.converter.convertExpression(
				new Expression(OR,
						new Expression(EQ, new Key("status"), new Value("active")),
						new Expression(EQ, new Key("status"), new Value("pending"))));

		assertThat(result).isEqualTo(
				"JSON_VALUE(metadata, '$.status') = 'active' OR JSON_VALUE(metadata, '$.status') = 'pending'");
	}

	@Test
	public void testInExpression() {
		// category IN ["A", "B", "C"]
		String result = this.converter.convertExpression(
				new Expression(IN, new Key("category"), new Value(List.of("A", "B", "C"))));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.category') IN ('A', 'B', 'C')");
	}

	@Test
	public void testNotInExpression() {
		// status NIN ["deleted", "archived"]
		String result = this.converter.convertExpression(
				new Expression(NIN, new Key("status"), new Value(List.of("deleted", "archived"))));

		assertThat(result).isEqualTo("NOT JSON_VALUE(metadata, '$.status') IN ('deleted', 'archived')");
	}

	@Test
	public void testInWithNumbersExpression() {
		// code IN [100, 200, 300]
		String result = this.converter.convertExpression(
				new Expression(IN, new Key("code"), new Value(List.of(100, 200, 300))));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.code') IN (100, 200, 300)");
	}

	@Test
	public void testBooleanExpression() {
		// isActive == true
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("isActive"), new Value(true)));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.isActive') = 1");
	}

	@Test
	public void testBooleanFalseExpression() {
		// isDeleted == false
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("isDeleted"), new Value(false)));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.isDeleted') = 0");
	}

	@Test
	public void testGroupExpression() {
		// (year >= 2020 OR country == "KR") AND status == "active"
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Group(new Expression(OR,
								new Expression(GTE, new Key("year"), new Value(2020)),
								new Expression(EQ, new Key("country"), new Value("KR")))),
						new Expression(EQ, new Key("status"), new Value("active"))));

		assertThat(result).isEqualTo(
				"(CAST(JSON_VALUE(metadata, '$.year') AS BIGINT) >= 2020 OR JSON_VALUE(metadata, '$.country') = 'KR') AND JSON_VALUE(metadata, '$.status') = 'active'");
	}

	@Test
	public void testNestedGroupExpression() {
		// ((type == "premium" AND level > 5) OR (type == "basic" AND level > 10)) AND active == true
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Group(new Expression(OR,
								new Group(new Expression(AND,
										new Expression(EQ, new Key("type"), new Value("premium")),
										new Expression(GT, new Key("level"), new Value(5)))),
								new Group(new Expression(AND,
										new Expression(EQ, new Key("type"), new Value("basic")),
										new Expression(GT, new Key("level"), new Value(10)))))),
						new Expression(EQ, new Key("active"), new Value(true))));

		assertThat(result).isEqualTo(
				"((JSON_VALUE(metadata, '$.type') = 'premium' AND CAST(JSON_VALUE(metadata, '$.level') AS BIGINT) > 5) OR (JSON_VALUE(metadata, '$.type') = 'basic' AND CAST(JSON_VALUE(metadata, '$.level') AS BIGINT) > 10)) AND JSON_VALUE(metadata, '$.active') = 1");
	}

	@Test
	public void testComplexAndOrCombination() {
		// (category == "A" OR category == "B") AND (value >= 50 AND value <= 100)
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Group(new Expression(OR,
								new Expression(EQ, new Key("category"), new Value("A")),
								new Expression(EQ, new Key("category"), new Value("B")))),
						new Group(new Expression(AND,
								new Expression(GTE, new Key("value"), new Value(50)),
								new Expression(LTE, new Key("value"), new Value(100))))));

		assertThat(result).isEqualTo(
				"(JSON_VALUE(metadata, '$.category') = 'A' OR JSON_VALUE(metadata, '$.category') = 'B') AND (CAST(JSON_VALUE(metadata, '$.value') AS BIGINT) >= 50 AND CAST(JSON_VALUE(metadata, '$.value') AS BIGINT) <= 100)");
	}

	@Test
	public void testNegativeNumbers() {
		// temperature >= -10.5 AND temperature <= 40.0
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Expression(GTE, new Key("temperature"), new Value(-10.5)),
						new Expression(LTE, new Key("temperature"), new Value(40.0))));

		assertThat(result).isEqualTo(
				"CAST(JSON_VALUE(metadata, '$.temperature') AS FLOAT) >= -10.5 AND CAST(JSON_VALUE(metadata, '$.temperature') AS FLOAT) <= 40.0");
	}

	@Test
	public void testSqlInjectionPrevention() {
		// name == "test'; DROP TABLE users; --"
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("name"), new Value("test'; DROP TABLE users; --")));

		// Single quotes should be escaped
		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.name') = 'test''; DROP TABLE users; --'");
	}

	@Test
	public void testSpecialCharactersInValue() {
		// description == "Hello 'World' & \"Test\""
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("description"), new Value("Hello 'World' & \"Test\"")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.description') = 'Hello ''World'' & \"Test\"'");
	}

	@Test
	public void testComplexIdentifiers() {
		// "field name" == "value"
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("\"field name\""), new Value("value")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.field name') = 'value'");
	}

	@Test
	public void testIsNullExpression() {
		// deletedAt IS NULL
		String result = this.converter.convertExpression(
				new Expression(ISNULL, new Key("deletedAt")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.deletedAt') IS NULL");
	}

	@Test
	public void testIsNotNullExpression() {
		// createdAt IS NOT NULL
		String result = this.converter.convertExpression(
				new Expression(ISNOTNULL, new Key("createdAt")));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.createdAt') IS NOT NULL");
	}

	@Test
	public void testCustomMetadataColumn() {
		// Custom metadata column name
		FilterExpressionConverter customConverter = new SqlServerFilterExpressionConverter("custom_metadata");

		String result = customConverter.convertExpression(
				new Expression(EQ, new Key("country"), new Value("KR")));

		assertThat(result).isEqualTo("JSON_VALUE(custom_metadata, '$.country') = 'KR'");
	}

	@Test
	public void testZeroValue() {
		// count == 0
		String result = this.converter.convertExpression(
				new Expression(EQ, new Key("count"), new Value(0)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.count') AS BIGINT) = 0");
	}

	@Test
	public void testSingleElementList() {
		// tag IN ["single"]
		String result = this.converter.convertExpression(
				new Expression(IN, new Key("tag"), new Value(List.of("single"))));

		assertThat(result).isEqualTo("JSON_VALUE(metadata, '$.tag') IN ('single')");
	}

	@Test
	public void testMultipleOrConditions() {
		// status == "A" OR status == "B" OR status == "C"
		String result = this.converter.convertExpression(
				new Expression(OR,
						new Expression(OR,
								new Expression(EQ, new Key("status"), new Value("A")),
								new Expression(EQ, new Key("status"), new Value("B"))),
						new Expression(EQ, new Key("status"), new Value("C"))));

		assertThat(result).isEqualTo(
				"JSON_VALUE(metadata, '$.status') = 'A' OR JSON_VALUE(metadata, '$.status') = 'B' OR JSON_VALUE(metadata, '$.status') = 'C'");
	}

	@Test
	public void testMixedDataTypes() {
		// name == "test" AND count >= 5 AND enabled == true AND ratio <= 0.95
		String result = this.converter.convertExpression(
				new Expression(AND,
						new Expression(AND,
								new Expression(AND,
										new Expression(EQ, new Key("name"), new Value("test")),
										new Expression(GTE, new Key("count"), new Value(5))),
								new Expression(EQ, new Key("enabled"), new Value(true))),
						new Expression(LTE, new Key("ratio"), new Value(0.95))));

		assertThat(result).isEqualTo(
				"JSON_VALUE(metadata, '$.name') = 'test' AND CAST(JSON_VALUE(metadata, '$.count') AS BIGINT) >= 5 AND JSON_VALUE(metadata, '$.enabled') = 1 AND CAST(JSON_VALUE(metadata, '$.ratio') AS FLOAT) <= 0.95");
	}

	@Test
	public void testLongIntegerValue() {
		// bigNumber > 9999999999
		String result = this.converter.convertExpression(
				new Expression(GT, new Key("bigNumber"), new Value(9999999999L)));

		assertThat(result).isEqualTo("CAST(JSON_VALUE(metadata, '$.bigNumber') AS BIGINT) > 9999999999");
	}

}
